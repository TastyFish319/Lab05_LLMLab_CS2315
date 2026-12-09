import torch
import torch.nn as nn
from einops import einsum

class RoPE(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None
    ):
        super().__init__()
        assert d_k % 2 == 0

        omega = 1.0 / (
            theta ** (
                torch.arange(
                    0, d_k, 2, 
                    device=device,
                    dtype=torch.float32
                ) / d_k
            )
        )
        positions = torch.arange(
            max_seq_len,
            device=device,
            dtype=torch.float32
        )
        angles = einsum(positions, omega, "pos, angle -> pos angle") # angles = torch.outer(positions, omega)

        self.register_buffer(
            "cos_cache",
            torch.cos(angles),
            persistent=False
        )
        self.register_buffer(
            "sin_cache",
            torch.sin(angles),
            persistent=False
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor
    ) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        # 1. Pick out the cosine and sine that we need from buffer according to the token positions
        cos = self.cos_cache[token_positions]
        sin = self.sin_cache[token_positions]

        # 2. Divide token dimensions into odd group and even group, separate them into two tensors
        #    NOTICE that cos and sin already have a step of 2 (dimension-wise), so that the indecies are already aligned
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        # 3. Apply rotation
        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos

        # 4. Put together even and odd tensors, forming the complete rotated tensor
        rotated = torch.stack(
            (rotated_even, rotated_odd),
            dim=-1
        )
        rotated = rotated.flatten(-2)
        return rotated.to(in_dtype)