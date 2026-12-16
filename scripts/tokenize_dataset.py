import argparse
import codecs
import shutil
import time
import numpy as np

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from cs336_basics.bpe import find_chunk_boundaries
from cs336_basics.tokenizer import Tokenizer

SPECIAL_TOKEN = "<|endoftext|>"


def read_file_chunk(
    input_path: Path,
    start: int,
    end: int
) -> Iterator[bytes]:
    with open(input_path, "rb") as f:
        f.seek(start)
        while start < end:
            chunk = f.read(min(64 * 1024, end - start))
            if not chunk:
                raise EOFError(f"Unexpected end of file: {input_path}")
            start += len(chunk)
            yield chunk


def encode_file_chunk(
    task: tuple[Path, int, int, Path, Path, Path]
) -> int:
    input_path, start, end, vocab_path, merges_path, output_path = task

    # 1. Load the same vocabulary and merge rules in each worker
    tokenizer = Tokenizer.from_files(
        vocab_path,
        merges_path,
        special_tokens=[SPECIAL_TOKEN],
        cache_size=32768
    )

    if min(tokenizer.vocab) < 0 or max(tokenizer.vocab) > np.iinfo(np.uint16).max:
        raise ValueError("Token IDs must fit in uint16")

    # 2. Decode incrementally in case a UTF-8 character spans two reads
    chunks = read_file_chunk(input_path, start, end)
    text = codecs.iterdecode(chunks, "utf-8")       # handle incremental decoding
    token_ids = tokenizer.encode_iterable(text)

    # 3. Write a batch of token IDs at a time
    num_tokens = 0
    with open(output_path, "wb") as f:
        while True:
            batch = np.fromiter(
                islice(token_ids, 65536),
                dtype=np.uint16
            )
            if batch.size == 0:
                break

            batch.tofile(f)
            num_tokens += batch.size

    return num_tokens


def encode_dataset(
    input_path: Path,
    output_path: Path,
    vocab_path: Path,
    merges_path: Path,
    num_processes: int = 1
) -> int:
    if num_processes < 1:
        raise ValueError("num_processes must be positive")
    if output_path.resolve() in (input_path.resolve(), vocab_path.resolve(), merges_path.resolve()):
        raise ValueError("Output path must differ from input files")

    # 1. Split the dataset at document boundaries
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            f,
            num_processes,
            SPECIAL_TOKEN.encode("utf-8")
        )

    if len(boundaries) < 2:
        raise ValueError(f"Empty dataset: {input_path}")

    # 2. Encode independent chunks in parallel
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        parts = [Path(tmp) / f"{i}.bin" for i in range(len(boundaries) - 1)]
        tasks = [
            (input_path, start, end, vocab_path, merges_path, part)
            for start, end, part in zip(boundaries[:-1], boundaries[1:], parts)
        ]

        if len(tasks) == 1:
            num_tokens = encode_file_chunk(tasks[0])
        else:
            with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
                num_tokens = sum(executor.map(encode_file_chunk, tasks))

        # 3. Concatenate chunks in their original order
        result = parts[0]
        with open(result, "ab") as out:
            for part in parts[1:]:
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, out)
                part.unlink()

        # Only replace the output after the entire split is encoded
        result.replace(output_path)

    return num_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["tinystories", "owt"],
        default="tinystories"
    )
    parser.add_argument(
        "--split",
        choices=["train", "valid", "both"],
        default="both"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--num-processes", type=int, default=4)
    args = parser.parse_args()

    # 1. Locate the vocabulary, merge rules and text files
    dataset = args.dataset
    vocab_path = args.tokenizer_dir / f"{dataset}_vocab.pkl"
    merges_path = args.tokenizer_dir / f"{dataset}_merges.pkl"
    prefix = "TinyStoriesV2-GPT4-" if dataset == "tinystories" else "owt_"
    splits = ["train", "valid"] if args.split == "both" else [args.split]

    for path in (vocab_path, merges_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    for split in splits:
        input_path = args.data_dir / f"{prefix}{split}.txt"
        output_path = args.output_dir / f"{dataset}_{split}.bin"
        num_bytes = input_path.stat().st_size

        print("=" * 60)
        print(f"Input path:    {input_path}")
        print(f"Dataset size:  {num_bytes / 1024**2:.2f} MiB")
        print(f"Num processes: {args.num_processes}", flush=True)

        # 2. Encode the dataset
        start_time = time.perf_counter()
        num_tokens = encode_dataset(
            input_path,
            output_path,
            vocab_path,
            merges_path,
            args.num_processes
        )
        elapsed_time = time.perf_counter() - start_time

        # 3. Print encoding results
        print(f"Encoding time: {elapsed_time:.2f} s")
        print(f"Token count:   {num_tokens:,}")
        print(f"Bytes/token:   {num_bytes / num_tokens:.3f}")
        print(f"Throughput:    {num_bytes / elapsed_time:,.0f} bytes/s")
        print(f"Saved to:      {output_path} (uint16)")
        print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
