import codecs
import heapq
from dataclasses import dataclass
import io
import os
import warnings
from array import array
from itertools import batched
import regex as re

from collections import Counter, defaultdict
from typing import BinaryIO
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

Pair = tuple[bytes, bytes]
Word = tuple[bytes, ...]

PREPAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PREPAT_compile = re.compile(PREPAT)


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = max(4096, 2 * len(split_special_token))  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        if initial_position <= chunk_boundaries[bi - 1]:
            chunk_boundaries[bi] = chunk_boundaries[bi - 1]
            continue
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            # Keep enough overlap for a delimiter spanning two reads.
            if len(mini_chunk) < mini_chunk_size:
                chunk_boundaries[bi] = file_size
                break
            initial_position += mini_chunk_size - len(split_special_token) + 1
            file.seek(initial_position)

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def split_special(text: str, special_tokens: list[str]) -> list[str]:
    if not special_tokens:
        return [text]

    PAT = "|".join(re.escape(token) for token in special_tokens)
    splited = re.split(PAT, text)
    return splited


def pretokenize(text: str) -> Counter[str]:
    counter = Counter()
    for item in PREPAT_compile.finditer(text):
        pretoken = item.group()
        counter[pretoken] += 1
    return counter


_READ_SIZE = 1024 * 1024
_TASK_SIZE = 16 * _READ_SIZE
ChunkTask = tuple[str | bytes, int, int, list[str]]


def pretokenize_file_chunk(task: ChunkTask, *, normalize_newlines: bool = False) -> Counter[str]:
    """Count complete pretokens, carrying unfinished matches across reads."""
    path, start, end, special_tokens = task
    special = re.compile("|".join(map(re.escape, special_tokens))) if special_tokens else None
    max_special = max(map(len, special_tokens), default=0)
    decoder = codecs.getincrementaldecoder("utf-8")()
    if normalize_newlines:
        # The original single-process path opened the file in text mode.
        decoder = io.IncrementalNewlineDecoder(decoder, translate=True)
    counts: Counter[str] = Counter()
    tail = ""
    with open(path, "rb") as file:
        file.seek(start)
        remaining = end - start
        while remaining:
            block = file.read(min(remaining, _READ_SIZE))
            if not block:
                raise EOFError("BPE input was truncated during training")
            remaining -= len(block)
            text = tail + decoder.decode(block, final=not remaining)
            # A partial delimiter may still change where the last document ends.
            limit = len(text) - max_special if remaining else len(text)
            pos = 0
            if special:
                for match in special.finditer(text):
                    if match.start() > limit:
                        break
                    counts.update(m.group() for m in PREPAT_compile.finditer(text, pos, match.start()))
                    pos = match.end()

            # Allow two characters of lookahead for contractions such as 're.
            for match in PREPAT_compile.finditer(text, pos):
                if remaining and match.end() > limit - 2:
                    break
                counts[match.group()] += 1
                pos = match.end()
            tail = text[pos:]
    return counts


def _count_file(input_path, special_tokens: list[str], num_processes: int) -> Counter[str]:
    path = os.fspath(input_path)
    size = os.path.getsize(path)
    delimiter = "<|endoftext|>"
    if num_processes == 1 or delimiter not in special_tokens:
        return pretokenize_file_chunk((path, 0, size, special_tokens), normalize_newlines=num_processes == 1)

    with open(path, "rb") as file:
        chunks = max(num_processes, (size + _TASK_SIZE - 1) // _TASK_SIZE)
        boundaries = find_chunk_boundaries(file, chunks, delimiter.encode())
    tasks = [(path, start, end, special_tokens) for start, end in zip(boundaries, boundaries[1:])]
    if len(tasks) <= 1:
        return pretokenize_file_chunk((path, 0, size, special_tokens))

    workers = min(num_processes, len(tasks))
    counts: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("forkserver")) as executor:
        try:
            first = executor.submit(pretokenize_file_chunk, tasks[0])
        except PermissionError:
            warnings.warn("forkserver startup denied, using single-process BPE training", RuntimeWarning, stacklevel=2)
            return pretokenize_file_chunk((path, 0, size, special_tokens))

        others = executor.map(pretokenize_file_chunk, tasks[1:workers])
        counts.update(first.result())
        del first
        for partial in others:
            counts.update(partial)
        # Bound queued results even if an early chunk is slow.
        for batch in batched(tasks[workers:], workers):
            for partial in executor.map(pretokenize_file_chunk, batch):
                counts.update(partial)
    return counts


def get_pairs(word: Word) -> Counter[Pair]:
    return Counter(zip(word, word[1:]))


def merge_word(
    word: Word,
    best_pair: Pair,
    merged: bytes | None = None,
) -> Word:
    if merged is None:
        merged = best_pair[0] + best_pair[1]
    new_word = []
    i = 0

    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == best_pair:
            new_word.append(merged)
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    return tuple(new_word)


@dataclass(slots=True)
class _Candidate:
    pair: Pair
    frequency: int

    def __lt__(self, other: "_Candidate") -> bool:
        # heapq is a min-heap. Reverse both parts of the original max key.
        if self.frequency != other.frequency:
            return self.frequency > other.frequency
        return self.pair > other.pair


def _build_heap(counts: Counter[Pair]) -> list[_Candidate]:
    heap = [_Candidate(pair, count) for pair, count in counts.items()]
    heapq.heapify(heap)
    return heap


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_processes=4,
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Main function for training bpe, also the api.
    """
    total_count = _count_file(input_path, special_tokens, num_processes)

    # Initialization stage
    vocab = {i: bytes([i]) for i in range(256)}
    vocab.update({i + 256: special_tokens[i].encode("utf-8") for i in range(len(special_tokens))})
    merges: list[tuple[bytes, bytes]] = []

    # Transfer strings in total_count into byte strings
    # Using lists to store, instead of Counters
    # Easier to update, and assigns a unique id to each word(the index)
    words: list[Word] = []
    weights: list[int] = []
    for key, freq in total_count.items():
        raw = key.encode("utf-8")
        if len(raw) > 1:
            words.append(tuple(vocab[b] for b in raw))
            weights.append(freq)
    del total_count

    # Count adjacent byte pairs
    # Mapping each byte pair to the words that contains it
    pair_count: Counter[Pair] = Counter()
    pair_to_words: dict[Pair, array] = defaultdict(lambda: array("I"))
    for word_id, (word, weight) in enumerate(zip(words, weights)):
        for pair, times in get_pairs(word).items():
            pair_count[pair] += times * weight
            pair_to_words[pair].append(word_id)

    heap = _build_heap(pair_count)
    while len(vocab) < vocab_size and pair_count:
        # Existing pairs can only lose occurrences. Their stored frequencies
        # are upper bounds, so refresh them only when they reach the top.
        while True:
            candidate = heapq.heappop(heap)
            best_pair = candidate.pair
            current = pair_count.get(best_pair)
            if current == candidate.frequency:
                break
            if current:
                candidate.frequency = current
                heapq.heappush(heap, candidate)

        created: list[Pair] = []

        merged = best_pair[0] + best_pair[1]
        # Compact append-only postings. A merge only creates pairs containing
        # the new symbol, so a lost pair cannot reappear in the same word.
        for word_id in pair_to_words.pop(best_pair):
            word = words[word_id]
            old_pairs = get_pairs(word)
            if best_pair not in old_pairs:  # stale posting
                continue
            weight = weights[word_id]
            new_word = merge_word(word, best_pair, merged)
            words[word_id] = new_word if len(new_word) > 1 else ()
            new_pairs = get_pairs(new_word)
            for pair, times in old_pairs.items():
                removed = times - new_pairs.get(pair, 0)
                if removed:
                    pair_count[pair] -= removed * weight
                    if not pair_count[pair]:
                        del pair_count[pair]
                        pair_to_words.pop(pair, None)
            for pair, times in new_pairs.items():
                if pair not in old_pairs:
                    if pair not in pair_count:
                        created.append(pair)
                    pair_count[pair] += times * weight
                    pair_to_words[pair].append(word_id)

        # Insert each new pair once, after all affected words have contributed.
        # Periodically discard dead entries to bound memory on long runs.
        if len(heap) > 2 * len(pair_count):
            heap.clear()
            heap = _build_heap(pair_count)
        else:
            for pair in created:
                heapq.heappush(heap, _Candidate(pair, pair_count[pair]))

        merges.append(best_pair)
        vocab[len(vocab)] = merged

    return vocab, merges
