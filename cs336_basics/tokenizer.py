import os
import pickle
import regex as re
from collections.abc import Iterator, Iterable
from collections import deque
from functools import lru_cache

Pair = tuple[bytes, bytes]
Word = tuple[bytes, ...]

PREPAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PREPAT_compile = re.compile(PREPAT)

class Tokenizer:
    def __init__(
        self, 
        vocab: dict[int, bytes], 
        merges: list[Pair], 
        special_tokens: list[str] | None = None,
        *,
        cache_size: int = 4096
    ):
        # 1. Basics
        self.vocab = vocab.copy()
        self.token_to_id = {
            tok: key for key, tok in vocab.items()
        }
        self.merge_ranks = {
            pair: i for i, pair in enumerate(merges)
        }

        # 2. Special Tokens
        self.special_tokens: set[str] = set(special_tokens or [])

        next_id = max(self.vocab, default=-1) + 1

        for token in special_tokens or []:
            token_bytes = token.encode("utf-8")

            if token_bytes not in self.token_to_id:
                self.vocab[next_id] = token_bytes
                self.token_to_id[token_bytes] = next_id
                next_id += 1

        # 3. Special token patterns
        if self.special_tokens:
            sorted_tokens = sorted(
                self.special_tokens,
                key=len,
                reverse=True
            )

            pattern = "(" + "|".join(
                re.escape(token) for token in sorted_tokens
            ) + ")"

            self.special_pattern = re.compile(pattern)
        else:
            self.special_pattern = None

        # 4. Create cache of an object's own
        self._apply_bpe = lru_cache(maxsize=cache_size)(
            self._apply_bpe
        )

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
        *,
        cache_size: int = 4096
    ):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens, cache_size=cache_size)

    def decode(self, ids: list[int]) -> str:
        return b"".join(
            self.vocab[token_id] for token_id in ids
        ).decode("utf-8", errors="replace")
    

    def _split_special_token(self, text: str) -> list[str]:
        if self.special_pattern is None:
            return [text]
        return self.special_pattern.split(text)

    def _pretokenize(self, text: str) -> Iterator[str]:
        for pretok in PREPAT_compile.finditer(text):
            yield pretok.group()

    def _best_pair(self, tokens: list[bytes]) -> Pair | None:
        best_pair = None
        best_rank = float("inf")

        for pair in zip(tokens, tokens[1:]):
            rank = self.merge_ranks.get(pair, float("inf"))
            if rank < best_rank:
                best_rank = rank
                best_pair = pair
        return best_pair

    def _apply_bpe(self, pretoken: bytes) -> tuple[bytes, ...]:
        tokens = [bytes([b]) for b in pretoken]
        while len(tokens) > 1:
            best_pair = self._best_pair(tokens)
            if best_pair is None:
                break
            else:
                tokens = self._merge_pair(tokens, best_pair)
        return tuple(tokens)

    @staticmethod
    def _merge_pair(
        tokens: list[bytes],
        pair: Pair
    ) -> list[bytes]:
        merged = []
        i = 0

        while i < len(tokens):
            if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
                merged.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        return merged


    def encode(self, text: str) -> list[int]:
        ids = []
        for part in self._split_special_token(text):
            if part in self.special_tokens:
                token = part.encode("utf-8")
                ids.append(self.token_to_id[token])
            else:
                for pretoken in self._pretokenize(part):
                    tokens = self._apply_bpe(pretoken.encode("utf-8"))
                    ids.extend(self.token_to_id[token] for token in tokens)
        return ids


    def encode_iterable(
        self,
        iterable: Iterable[str]
    ) -> Iterator[int]:
        buffer = ""

        # Reserve enough characters for incomplete special tokens
        max_special_len = max(map(len, self.special_tokens), default=1)
        reserve = max_special_len - 1

        for chunk in iterable:
            buffer += chunk

            safe_end = max(0, len(buffer) - reserve)
            start = 0
            normal_end = safe_end

            # 1. Encode confirmed special-token segments
            if self.special_pattern is not None:
                for match in self.special_pattern.finditer(buffer):
                    if match.end() > safe_end:
                        normal_end = min(normal_end, match.start())
                        break

                    yield from self.encode(buffer[start:match.end()])
                    start = match.end()

            # 2. Encode ordinary pre-tokens
            # Keep the last two pre-tokens in the buffer
            pending = deque()

            for match in PREPAT_compile.finditer(
                buffer,
                pos=start,
                endpos=normal_end
            ):
                pending.append(match)

                if len(pending) > 2:
                    ready = pending.popleft()
                    tokens = self._apply_bpe(ready.group().encode("utf-8"))

                    yield from (
                        self.token_to_id[token]
                        for token in tokens
                    )

                    start = ready.end()

            # 3. Remove the encoded prefix
            buffer = buffer[start:]

        # 4. Flush the remaining buffer
        yield from self.encode(buffer)


