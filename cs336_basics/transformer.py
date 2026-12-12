import torch
import torch.nn as nn

from cs336_basics.rmsnorm_module import RMSNorm
from cs336_basics.rope_module import RoPE
from cs336_basics.swiglu_module import SwiGLU
from cs336_basics.attention_module import MultiHeadSelfAttention
from cs336_basics.embedding_module import Embedding
from cs336_basics.linear_module import Linear

class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        eps: float = 1e-5,
        rope: RoPE | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()

        self.attn = MultiHeadSelfAttention(
            d_model,
            num_heads,
            rope=rope,
            device=device,
            dtype=dtype
        )
        self.attn_norm = RMSNorm(
            d_model,
            eps,
            device=device,
            dtype=dtype
        )
        
        self.ffn = SwiGLU(
            d_model,
            d_ff,
            device=device,
            dtype=dtype
        )
        self.ffn_norm = RMSNorm(
            d_model,
            eps,
            device=device,
            dtype=dtype
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), token_positions)
        x = x + self.ffn(self.ffn_norm(x))
        return x

class TransformerLM(nn.Module):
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
        dtype: torch.dtype | None = None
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
        self.rope = RoPE(
            theta=theta,
            d_k = d_model // num_heads,
            max_seq_len=context_length,
            device=device
        )
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                eps=eps,
                rope=self.rope,
                device=device,
                dtype=dtype
            )
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(
            d_model=d_model,
            eps=eps,
            device=device,
            dtype=dtype
        )
        self.lm_head = Linear(
            in_features=d_model,
            out_features=vocab_size,
            device=device,
            dtype=dtype
        )

    def forward(
        self, 
        token_ids: torch.Tensor
    ) -> torch.Tensor:
        seq_len = token_ids.shape[-1]
        assert seq_len <= self.context_length

        token_positions = torch.arange(
            seq_len,
            device=token_ids.device
        )
        x = self.ebd(token_ids)
        for layer in self.layers:
            x = layer(x, token_positions)
        x = self.final_norm(x)
        return self.lm_head(x)