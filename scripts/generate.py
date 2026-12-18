"""Generate text from a trained CS336 Transformer checkpoint."""

import argparse
import json
import math
from pathlib import Path

import torch

from cs336_basics.attention_module import softmax
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.ablations import AblationTransformerLM, build_model
from cs336_basics.transformer import TransformerLM

END_OF_TEXT = "<|endoftext|>"


def load_model(checkpoint_path: Path, device: str) -> TransformerLM | AblationTransformerLM:
    # Reuse the architecture saved in the experiment directory.
    config_path = checkpoint_path.with_name("config.json")
    args = json.loads(config_path.read_text(encoding="utf-8"))["args"]
    model = build_model(
        ablation=args.get("ablation", "baseline"),
        vocab_size=args["vocab_size"],
        context_length=args["context_length"],
        num_layers=args["num_layers"],
        d_model=args["d_model"],
        num_heads=args["num_heads"],
        d_ff=args["d_ff"],
        theta=args["rope_theta"]
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float
) -> int:
    if temperature == 0:
        return logits.argmax().item()

    # Keep the smallest prefix whose cumulative probability reaches top_p.
    probs = softmax(logits.float() / temperature, dim=-1)
    if top_p == 1:
        return torch.multinomial(probs, 1).item()

    probs, indices = torch.sort(probs, descending=True)
    cumulative = probs.cumsum(dim=-1)
    probs[1:] = probs[1:].masked_fill(cumulative[:-1] >= top_p, 0)
    return indices[torch.multinomial(probs, 1)].item()


@torch.inference_mode()
def generate(
    model: TransformerLM | AblationTransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9
) -> str:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    # 1. Encode the prompt. An empty prompt starts a new document.
    eos_id = tokenizer.token_to_id[END_OF_TEXT.encode("utf-8")]
    ids = tokenizer.encode(prompt) or [eos_id]
    device = next(model.parameters()).device

    # 2. Sample from the last position of a sliding context window.
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-model.context_length:]], dtype=torch.long, device=device)
        logits = model(x)[0, -1]
        next_id = sample_next_token(logits, temperature, top_p)
        if next_id == eos_id:
            break
        ids.append(next_id)

    # 3. Decode all bytes together, excluding the implicit start token.
    return tokenizer.decode(ids if prompt else ids[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--vocab", type=Path, default=Path("outputs/tinystories_vocab.pkl"))
    parser.add_argument("--merges", type=Path, default=Path("outputs/tinystories_merges.pkl"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(args.vocab, args.merges, special_tokens=[END_OF_TEXT])
    model = load_model(args.checkpoint, args.device)
    if tokenizer.vocab.keys() != set(range(model.lm_head.out_features)):
        parser.error("Tokenizer IDs do not match the model vocabulary size")

    torch.manual_seed(args.seed)
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_p))


if __name__ == "__main__":
    main()
