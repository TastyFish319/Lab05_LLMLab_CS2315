import torch
import torch.nn as nn

from cs336_basics.linear_module import Linear
from cs336_basics.swiglu_module import silu

class SiLUFFN(nn.Module):
    def __init__(
        self,
        d_model: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()

        # Match the parameter count of SwiGLU with two projections.
        self.d_ff = 4 * d_model
        self.w1 = Linear(
            d_model,
            self.d_ff,
            device=device,
            dtype=dtype
        )
        self.w2 = Linear(
            self.d_ff,
            d_model,
            device=device,
            dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)))
