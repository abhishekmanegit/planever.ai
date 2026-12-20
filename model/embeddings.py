"""Token and positional embeddings.

A Transformer has no built-in notion of order.  We add two learned vectors
to every token:

    x[t] = TokenEmbedding[token_id[t]] + PositionEmbedding[t]

* Token embedding: what the token means.
* Position embedding: where the token is in the sequence.

The result has shape ``(batch, time, n_embd)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig


class GPTEmbeddings(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        idx:
            Long tensor of shape ``(B, T)`` with token ids.

        Returns
        -------
        Tensor of shape ``(B, T, n_embd)``.
        """
        batch_size, seq_len = idx.shape
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size "
                f"{self.config.block_size}"
            )

        positions = torch.arange(seq_len, device=idx.device)
        token_vectors = self.token_embedding(idx)            # (B, T, C)
        position_vectors = self.position_embedding(positions)  # (T, C)
        x = token_vectors + position_vectors.unsqueeze(0)      # (B, T, C)
        return self.dropout(x)
