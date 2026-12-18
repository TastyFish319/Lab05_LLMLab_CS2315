import torch

from cs336_basics.transformer import TransformerLM
from cs336_basics.ablations.transformer import AblationTransformerLM

ABLATIONS = ("baseline", "no_rmsnorm", "post_norm", "nope", "silu")

def build_model(
    ablation: str,
    vocab_size: int,
    context_length: int,
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
    theta: float,
    eps: float = 1e-5,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None
) -> TransformerLM | AblationTransformerLM:
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {ablation}. Expected one of {ABLATIONS}")

    model_args = dict(
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        theta=theta,
        eps=eps,
        device=device,
        dtype=dtype
    )
    if ablation == "baseline":
        return TransformerLM(**model_args)

    norm_type = "pre"
    if ablation == "no_rmsnorm":
        norm_type = "none"
    elif ablation == "post_norm":
        norm_type = "post"

    return AblationTransformerLM(
        **model_args,
        norm_type=norm_type,
        use_rope=ablation != "nope",
        ffn_type="silu" if ablation == "silu" else "swiglu"
    )
