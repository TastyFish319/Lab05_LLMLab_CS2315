import torch
import torch.nn as nn
import math
from einops import einsum, rearrange
from cs336_basics.linear_module import Linear
from cs336_basics.rope_module import RoPE

def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    x_max = torch.amax(x, dim=dim, keepdim=True)
    exp_x = torch.exp(x - x_max)
    sum_exp_x = exp_x.sum(dim=dim, keepdim=True)
    return exp_x / sum_exp_x

def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None
) -> torch.Tensor:
    scaled_dp = einsum(
        Q, K, 
        "... len_q d_k, ... len_k d_k -> ... len_q len_k"
    ) / math.sqrt(Q.shape[-1])  

    if mask is not None:
        masked = scaled_dp.masked_fill(~mask, float("-inf"))
    else:
        masked = scaled_dp

    score = softmax(masked, dim=-1)
    output = einsum(
        score, V,
        "... len_q len_k, ... len_k d_v -> ... len_q d_v"
    )
    return output

class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RoPE | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        assert num_heads > 0
        assert d_model % num_heads == 0

        # 1. Basic arguments
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.rope = rope

        # 2. Big QKV projection (linear layer, QKV glued together)
        self.qkv_proj = Linear(
            in_features=d_model,
            out_features=3 * d_model,
            device=device,
            dtype=dtype
        )

        # 3. Output projection
        self.o_proj = Linear(
            in_features=d_model,
            out_features=d_model,
            device=device,
            dtype=dtype
        )

    def forward(
        self, 
        x: torch.Tensor, 
        token_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        # 1. Generate Q, K, V
        seq_len = x.shape[-2]
        qkv = self.qkv_proj(x)
        Q, K, V = qkv.chunk(3, dim=-1)

        # 2. Devide attention heads
        Q, K, V = (
            rearrange(
                t,
                "... seq_len (heads d_head) -> ... heads seq_len d_head",
                heads = self.num_heads
            ) for t in (Q, K, V)
        )
        # alternative: RoPE
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(
                    seq_len,
                    device=x.device
                )
            token_positions = token_positions.unsqueeze(dim=-2) # to align with the head dimension, enabling PyTorch broadcasting
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        # 3. Generate causal mask
        mask = torch.ones(
            seq_len, seq_len,
            device=x.device,
            dtype=torch.bool
        ).tril()

        # 4. Calculate self-attention with causal mask
        attention = scaled_dot_product_attention(
            Q, K, V, mask
        )

        # 5. Merge different heads and apply output projection
        attention = rearrange(
            attention,
            "... heads seq_len d_head -> ... seq_len (heads d_head)"
        )
        return self.o_proj(attention)