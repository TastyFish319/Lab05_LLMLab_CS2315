import argparse
import pickle
import resource
import time

from pathlib import Path

from cs336_basics.bpe_optimized import train_bpe

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
    "--input-path",
    type=Path,
    default=PROJECT_ROOT / "data/owt_train.txt"
)
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32000
    )
    parser.add_argument(
        "--num-processes",
        type=int,
        default=4
    )
    parser.add_argument(
    "--output-dir",
    type=Path,
    default=PROJECT_ROOT / "outputs"
)

    args = parser.parse_args()

    special_tokens = ["<|endoftext|>"]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.input_path.is_file():
        raise FileNotFoundError(args.input_path)

    # 1. Print training configuration
    print("=" * 60)
    print("BPE Training on OpenWebText")
    print("=" * 60)

    print(f"Input path:     {args.input_path}")
    print(f"Dataset size:   {args.input_path.stat().st_size / 1024**3:.2f} GiB")
    print(f"Vocab size:     {args.vocab_size}")
    print(f"Special tokens: {special_tokens}")
    print(f"Num processes:  {args.num_processes}")

    print("=" * 60, flush=True)

    # 2. Train BPE
    start_time = time.perf_counter()

    vocab, merges = train_bpe(
        input_path=args.input_path,
        vocab_size=args.vocab_size,
        special_tokens=special_tokens,
        num_processes=args.num_processes,
        verbose=False
    )

    elapsed_time = time.perf_counter() - start_time

    # 3. Record peak memory usage (Linux / WSL)
    peak_memory = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024**2

    # 4. Find the longest token
    longest_token = max(vocab.values(), key=len)

    # 5. Save vocabulary and merges
    vocab_path = args.output_dir / "owt_vocab.pkl"
    merges_path = args.output_dir / "owt_merges.pkl"

    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)

    with open(merges_path, "wb") as f:
        pickle.dump(merges, f)

    # 6. Print training results
    print("\n" + "=" * 60)
    print("Training Results")
    print("=" * 60)

    print(f"Training time:   {elapsed_time:.2f} s")
    print(f"                 {elapsed_time / 60:.2f} min")
    print(f"                 {elapsed_time / 3600:.4f} h")
    print(f"Parent peak RSS: {peak_memory:.2f} GiB")

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")

    print(f"Longest token:   {longest_token!r}")
    print(f"Decoded token:   {longest_token.decode('utf-8', errors='replace')!r}")
    print(f"Token length:    {len(longest_token)} bytes")

    print(f"Vocab saved to:  {vocab_path}")
    print(f"Merges saved to: {merges_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()