"""The AbhiAI GPT model: a decoder-only Transformer language model.

Data flow
---------
    token ids (B, T)
        -> token + positional embeddings          (B, T, C)
        -> N x TransformerBlock                    (B, T, C)
        -> final LayerNorm                         (B, T, C)
        -> LM head (linear projection to vocab)    (B, T, vocab)
        -> cross-entropy against next-token targets

During training, ``targets`` is the input shifted by one position.  During
generation, we only use the final time step and sample from its distribution.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, model_config_from_dict
from .transformer_block import TransformerBlock


class GPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList(
                    [TransformerBlock(config) for _ in range(config.n_layer)]
                ),
                ln_f=nn.LayerNorm(config.n_embd, eps=config.norm_eps),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the same matrix maps tokens -> vectors and
        # vectors -> token logits.  This saves parameters and often helps.
        if config.tie_weights:
            self.lm_head.weight = self.transformer.wte.weight

        self.apply(self._init_weights)

        # GPT-2 scaled initialization for residual output projections.
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(
                    param,
                    mean=0.0,
                    std=0.02 / math.sqrt(2 * config.n_layer),
                )

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        """
        Parameters
        ----------
        idx:
            ``(B, T)`` token ids.
        targets:
            Optional ``(B, T)`` next-token targets.  Use ``-100`` to ignore
            positions (needed for instruction fine-tuning).
        return_attn:
            If true, also return every block's attention weights.

        Returns
        -------
        ``(logits, loss)`` or ``(logits, loss, attentions)``.
        """
        batch_size, seq_len = idx.shape
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size "
                f"{self.config.block_size}"
            )

        positions = torch.arange(seq_len, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(positions).unsqueeze(0)
        x = self.transformer.drop(x)

        attentions = []
        for block in self.transformer.h:
            if return_attn:
                x, att = block(x, return_attn=True)
                attentions.append(att)
            else:
                x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        if return_attn:
            return logits, loss, attentions
        return logits, loss

    @torch.no_grad()
    def forward_cached(
        self,
        idx: torch.Tensor,
        past_key_values: Optional[list[Tuple[torch.Tensor, torch.Tensor]]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, list[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_len = idx.shape
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size "
                f"{self.config.block_size}"
            )
        if start_pos + seq_len > self.config.block_size:
            raise ValueError("Cached attention window exceeds block_size")

        positions = torch.arange(start_pos, start_pos + seq_len, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(positions).unsqueeze(0)
        x = self.transformer.drop(x)

        pasts = past_key_values or [None] * len(self.transformer.h)
        new_past: list[Tuple[torch.Tensor, torch.Tensor]] = []
        for block, past in zip(self.transformer.h, pasts):
            x, layer_past = block.forward_cached(x, past)
            new_past.append(layer_past)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        return logits, new_past

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive generation (delegates to :mod:`model.generate`)."""
        from .generate import generate

        return generate(
            model=self,
            idx=idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id,
        )

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
            n -= self.transformer.wte.weight.numel()
        return n

    def configure_optimizer(
        self,
        learning_rate: float,
        weight_decay: float,
        betas: Tuple[float, float] = (0.9, 0.95),
    ) -> torch.optim.Optimizer:
        """AdamW with weight decay applied only to matrices.

        Biases, LayerNorm weights and embeddings are not decayed, following
        the standard GPT training recipe.
        """
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() >= 2 and "embedding" not in name and "wte" not in name:
                decay.append(param)
            else:
                no_decay.append(param)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------
    def save_checkpoint(
        self,
        path: str | Path,
        optimizer: Optional[torch.optim.Optimizer] = None,
        step: int = 0,
        extra: Optional[dict] = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.state_dict(),
            "config": self.config.to_dict(),
            "step": step,
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> "GPT":
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        config = model_config_from_dict(checkpoint["config"])
        model = cls(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model
