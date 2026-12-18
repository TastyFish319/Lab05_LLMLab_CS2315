import torch
import torch.nn as nn

from cs336_basics.rmsnorm_module import RMSNorm
from cs336_basics.rope_module import RoPE
from cs336_basics.swiglu_module import SwiGLU
from cs336_basics.attention_module import MultiHeadSelfAttention
from cs336_basics.embedding_module import Embedding
from cs336_basics.linear_module import Linear
from cs336_basics.ablations.silu_ffn import SiLUFFN

class AblationTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        eps: float = 1e-5,
        rope: RoPE | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: str = "pre",
        ffn_type: str = "swiglu"
    ):
        super().__init__()
        if norm_type not in ("pre", "post", "none"):
            raise ValueError(f"Unknown norm_type: {norm_type}")
        self.norm_type = norm_type

        self.attn = MultiHeadSelfAttention(
            d_model,
            num_heads,
            rope=rope,
            device=device,
            dtype=dtype
        )

        if ffn_type == "swiglu":
            self.ffn = SwiGLU(
                d_model,
                d_ff,
                device=device,
                dtype=dtype
            )
        elif ffn_type == "silu":
            self.ffn = SiLUFFN(
                d_model,
                device=device,
                dtype=dtype
            )
        else:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")

        if norm_type == "none":
            self.attn_norm = nn.Identity()
            self.ffn_norm = nn.Identity()
        else:
            self.attn_norm = RMSNorm(d_model, eps, device=device, dtype=dtype)
            self.ffn_norm = RMSNorm(d_model, eps, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.norm_type == "post":
            x = self.attn_norm(x + self.attn(x, token_positions))
            x = self.ffn_norm(x + self.ffn(x))
        else:
            x = x + self.attn(self.attn_norm(x), token_positions)
            x = x + self.ffn(self.ffn_norm(x))
        return x

class AblationTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: str = "pre",
        use_rope: bool = True,
        ffn_type: str = "swiglu"
    ):
        super().__init__()
        assert num_heads > 0
        assert d_model % num_heads == 0
        assert num_layers > 0

        self.context_length = context_length
        self.ebd = Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            device=device,
            dtype=dtype
        )
        self.rope = None
        if use_rope:
            self.rope = RoPE(
                theta=theta,
                d_k=d_model // num_heads,
                max_seq_len=context_length,
                device=device
            )
        self.layers = nn.ModuleList([
            AblationTransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                eps=eps,
                rope=self.rope,
                device=device,
                dtype=dtype,
                norm_type=norm_type,
                ffn_type=ffn_type
            )
            for _ in range(num_layers)
        ])
        self.d_ff = self.layers[0].ffn.w1.out_features

        # Post-norm only changes the residual connections inside each block.
        if norm_type == "none":
            self.final_norm = nn.Identity()
        else:
            self.final_norm = RMSNorm(d_model, eps, device=device, dtype=dtype)
        self.lm_head = Linear(
            in_features=d_model,
            out_features=vocab_size,
            device=device,
            dtype=dtype
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[-1]
        assert seq_len <= self.context_length

        token_positions = None
        if self.rope is not None:
            token_positions = torch.arange(
                seq_len,
                device=token_ids.device
            )
        x = self.ebd(token_ids)
        for layer in self.layers:
            x = layer(x, token_positions)
        x = self.final_norm(x)
        return self.lm_head(x)
