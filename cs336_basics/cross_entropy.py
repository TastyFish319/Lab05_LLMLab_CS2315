import torch
from einops import reduce

def cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor
) -> torch.Tensor:
    shifted_logits = logits - reduce(logits, "... vocab_size -> ... 1", "max")
    log_sum_exp = torch.log(
        reduce(
            torch.exp(shifted_logits), 
            "... vocab_size -> ...", 
            "sum"
        )
    )
    target_logits = torch.gather(
        shifted_logits,
        dim=-1,
        index=targets.unsqueeze(-1)
    ).squeeze(-1)
    loss = log_sum_exp - target_logits
    return loss.mean()

