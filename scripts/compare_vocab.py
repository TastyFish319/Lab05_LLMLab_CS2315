import pickle

from pathlib import Path


def analyze_vocab(name: str, vocab_path: Path):
    with open(vocab_path, "rb") as f:
        vocab: dict[int, bytes] = pickle.load(f)

    tokens = list(vocab.values())

    avg_length = sum(map(len, tokens)) / len(tokens)

    longest_tokens = sorted(
        tokens,
        key=len,
        reverse=True
    )[:10]

    print("=" * 60)
    print(name)
    print("=" * 60)

    print(f"Vocabulary size:      {len(vocab)}")
    print(f"Average token length: {avg_length:.2f} bytes")

    print("\nTop 10 longest tokens:")

    for token in longest_tokens:
        text = token.decode("utf-8", errors="replace")
        print(f"{len(token):4d} bytes | {text!r}")

    return set(tokens)


def main():
    tinystories_tokens = analyze_vocab(
        "TinyStories",
        Path("outputs/tinystories_vocab.pkl")
    )

    owt_tokens = analyze_vocab(
        "OpenWebText",
        Path("outputs/owt_vocab.pkl")
    )

    shared_tokens = tinystories_tokens & owt_tokens
    union_tokens = tinystories_tokens | owt_tokens

    print("\n" + "=" * 60)
    print("Vocabulary Comparison")
    print("=" * 60)

    print(f"Shared tokens:          {len(shared_tokens)}")
    print(f"TinyStories-only tokens: {len(tinystories_tokens - owt_tokens)}")
    print(f"OpenWebText-only tokens: {len(owt_tokens - tinystories_tokens)}")

    print(
        f"TinyStories coverage:    "
        f"{len(shared_tokens) / len(tinystories_tokens):.2%}"
    )

    print(
        f"Jaccard similarity:      "
        f"{len(shared_tokens) / len(union_tokens):.2%}"
    )


if __name__ == "__main__":
    main()