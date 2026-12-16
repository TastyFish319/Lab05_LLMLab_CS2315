import torch

def top_p_sampling(
    probs: torch.Tensor,
    top_p: float
) -> torch.Tensor:
    # 1. Sample top_p tokens
    sorted_probs, sorted_indices = torch.sort(
        probs,
        dim=-1,
        descending=True
    )
    cumulative_probs = torch.cumsum(
        sorted_probs,
        dim=-1
    )
    remove_mask = cumulative_probs - sorted_probs >= top_p
    sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)

    # 2. Apply normalization again, so that the sum of probs still equals 1
    sorted_probs = sorted_probs / sorted_probs.sum(
        dim=-1,
        keepdim=True
    )
    sampled_indices = torch.multinomial(
        sorted_probs,
        num_samples=1
    )
    next_token = torch.gather(
        sorted_indices,
        dim=-1,
        index=sampled_indices
    )
    return next_token

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0
) -> torch.Tensor:
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    if temperature == 0:
        return torch.argmax(
            logits,
            dim=-1,
            keepdim=True
        )

    probs = torch.softmax(
        logits.float() / temperature,
        dim=-1
    )
    if top_p < 1.0:
        return top_p_sampling(probs, top_p)
    return torch.multinomial(
        probs,
        num_samples=1
    )

@torch.inference_mode()
def generate(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    max_new_tokens: int,
    context_length: int,
    eos_token_id: int | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0
) -> torch.Tensor:
    model.eval()

    for _ in range(max_new_tokens):
        input_ids = token_ids[:, -context_length:]
        logits = model(input_ids)
        next_logits = logits[:, -1, :]

        next_token = sample_next_token(
            next_logits,
            temperature=temperature,
            top_p=top_p
        )
        token_ids = torch.cat(
            [token_ids, next_token],
            dim=-1
        )
        if eos_token_id is not None:
            if next_token.item() == eos_token_id:
                break

    return token_ids