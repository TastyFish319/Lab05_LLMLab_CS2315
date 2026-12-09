import math
import torch
import torch.nn as nn
from cs336_basics.linear_module import Linear

def silu(x):
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(
        self, 
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()

        if d_ff is None:
            d_ff = 64 * math.ceil(8 * d_model / (3 * 64))

        self.w1 = Linear(
            d_model,
            d_ff,
            device,
            dtype
        )

        self.w2 = Linear(
            d_ff,
            d_model,
            device,
            dtype
        )

        self.w3 = Linear(
            d_model,
            d_ff,
            device,
            dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = silu(self.w1(x))
        value = self.w3(x)
        return self.w2(gate * value)