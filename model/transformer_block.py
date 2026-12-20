"""A single GPT decoder block and its feed-forward network.

Pre-LayerNorm layout (used by GPT-2 and most modern Transformers):

    x = x + Attention(LayerNorm(x))
    x = x + MLP(LayerNorm(x))

Residual connections let gradients flow directly through the network, which
is what makes deep stacks trainable.  LayerNorm stabilises the scale of
activations before each sub-layer.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .config import ModelConfig


class MLP(nn.Module):
    """Position-wise feed-forward network.

    The hidden width is usually 4x the embedding width.  It is applied
    independently to every token position, so it adds no cross-token mixing;
    attention is responsible for communication between tokens.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = int(config.mlp_ratio * config.n_embd)
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """One decoder-only Transformer layer."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.norm_eps)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if return_attn:
            attn_out, att = self.attn(self.ln_1(x), return_attn=True)
            x = x + attn_out
            x = x + self.mlp(self.ln_2(x))
            return x, att

        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_cached(
        self,
        x: torch.Tensor,
        past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        past_key, past_value = past if past is not None else (None, None)
        attn_out, key, value = self.attn.forward_cached(
            self.ln_1(x),
            past_key=past_key,
            past_value=past_value,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, (key, value)
