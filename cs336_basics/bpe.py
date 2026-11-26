import os
import regex as re

from collections import Counter

def split_special(
    text: str,
    special_tokens: list[str]
) -> list[str]:
    if not special_tokens:
        return [text]

    PAT = "|".join(re.escape(token) for token in special_tokens)
    splited = re.split(PAT, text)
    return splited

PREPAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PREPAT_compile = re.compile(PREPAT)

def pretokenize(text: str) -> Counter[str]:
    counter = Counter()
    for match in PREPAT_compile.finditer(text):
        pretoken = match.group()
        counter[pretoken] += 1
    return counter

def count_adjacent(
    byte_count: Counter[tuple[bytes, ...]]
) -> Counter[tuple[bytes, bytes]]:
    count: Counter[tuple[bytes, bytes]] = Counter()
    for key, freq in byte_count.items():
        for i in range(len(key) - 1):
            count[(key[i], key[i + 1])] += freq
    return count

def merge_once(
    byte_count: Counter[tuple[bytes, ...]], 
    best_pair: tuple[bytes, bytes], 
) -> Counter[tuple[bytes, ...]]:
    new_byte_count = Counter()
    for key, freq in byte_count.items():
        new_key = []
        i = 0
        n = len(key)
        while i < n:
            if i == n - 1 or (key[i], key[i + 1]) != best_pair:
                new_key.append(key[i])
                i += 1
            else:
                combined = best_pair[0] + best_pair[1]
                new_key.append(combined)
                i += 2
        new_byte_count[tuple(new_key)] += freq
    return new_byte_count



def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Main function for training bpe, also the api.
    """
    # Pretokenization stage
    total_count = Counter()
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    for chunks in split_special(text, special_tokens):
        total_count.update(pretokenize(chunks))

    # Initialization stage
    vocab = {i: bytes([i]) for i in range(256)}
    vocab.update({i + 256: special_tokens[i].encode("utf-8") for i in range(len(special_tokens))})
    merges: list[tuple[bytes, bytes]] = []

    # Transfer strings in total_count into byte strings
    byte_count = Counter()
    for key, freq in total_count.items():
        encoded = key.encode("utf-8")
        byte_str = tuple(bytes([b]) for b in encoded)
        byte_count[byte_str] += freq

    # Merge stage
    while len(vocab) < vocab_size:
        adjacent_bytes = count_adjacent(byte_count)
        if not adjacent_bytes:
            break

        best_pair, best_freq = max(
            adjacent_bytes.items(),
            key=lambda item: (item[1], item[0])
        )

        byte_count = merge_once(byte_count, best_pair)
        merges += [best_pair]
        vocab[len(vocab)] = best_pair[0] + best_pair[1]

    return vocab, merges