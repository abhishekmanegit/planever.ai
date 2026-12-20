"""Causal multi-head self-attention, implemented from first principles.

For each token we project its hidden vector into three vectors:

    Query (Q): "what am I looking for?"
    Key   (K): "what do I contain?"
    Value (V): "what information do I carry?"

Attention scores are dot products between queries and keys:

    scores = Q @ K^T / sqrt(head_dim)

A causal mask sets all positions in the future to ``-inf`` so token ``t``
can only attend to tokens ``<= t``.  Softmax turns the scores into weights,
and the output is a weighted sum of the value vectors.

Multiple heads run this operation in parallel on different subspaces,
then their outputs are concatenated and projected back to ``n_embd``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


@lru_cache(maxsize=256)
def make_causal_mask(
    seq_len: int,
    device: Optional[torch.device] = None,
    key_len: Optional[int] = None,
    cache_len: int = 0,
) -> torch.Tensor:
    """Boolean attention mask, shape ``(1, 1, query_len, key_len)``.

    ``True`` means the position is allowed to attend.
    """
    total_keys = seq_len if key_len is None else key_len
    query_positions = torch.arange(seq_len, device=device).unsqueeze(1) + cache_len
    key_positions = torch.arange(total_keys, device=device).unsqueeze(0)
    return (key_positions <= query_positions).view(1, 1, seq_len, total_keys)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (a.k.a. masked self-attention)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        # One fused projection produces Q, K and V for all heads.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Project the concatenated head outputs back to the residual width.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x:
            ``(B, T, C)`` hidden states.

        Returns
        -------
        ``(B, T, C)`` attention output, optionally with attention weights
        ``(B, n_head, T, T)``.
        """
        batch_size, seq_len, channels = x.shape

        # (B, T, 3C) -> three (B, T, C) tensors.
        query, key, value = self.c_attn(x).split(channels, dim=2)

        # Reshape to (B, n_head, T, head_dim) so each head attends separately.
        query = query.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (B, H, T, T)
        att = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal mask: position i may attend only to positions j <= i.
        causal_mask = make_causal_mask(seq_len, device=x.device)
        att = att.masked_fill(~causal_mask, float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Weighted sum of values: (B, H, T, head_dim)
        y = att @ value

        # Concatenate heads: (B, T, C)
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        y = self.resid_dropout(self.c_proj(y))

        if return_attn:
            return y, att
        return y

    def forward_cached(
        self,
        x: torch.Tensor,
        past_key: Optional[torch.Tensor] = None,
        past_value: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, channels = x.shape
        query, key, value = self.c_attn(x).split(channels, dim=2)

        query = query.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        cache_len = past_key.size(2) if past_key is not None else 0
        if past_key is not None and past_value is not None:
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)

        key_len = key.size(2)
        att = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = make_causal_mask(
            seq_len,
            x.device,
            key_len=key_len,
            cache_len=cache_len,
        )
        att = att.masked_fill(~causal_mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ value
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        y = self.resid_dropout(self.c_proj(y))
        return y, key, value


# Friendly alias used in the educational docs.
MultiHeadSelfAttention = CausalSelfAttention
