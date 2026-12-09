import torch
import torch.nn as nn
from einops import einsum, reduce

class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.gamma = nn.Parameter(
            torch.ones(
                d_model,
                device=device,
                dtype=dtype
            )
        )
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        ms = reduce(x ** 2, "... d_model -> ... 1", "mean")
        rms = x * torch.rsqrt(ms + self.eps)
        rms = rms * self.gamma

        return rms.to(in_dtype)
