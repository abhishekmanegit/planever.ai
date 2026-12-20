"""Autoregressive sampling strategies.

The model outputs a probability distribution over the next token.  We can:

* take the most likely token (greedy, temperature -> 0),
* sample proportionally (temperature = 1),
* sharpen/soften the distribution (temperature < 1 / > 1),
* keep only the top-k tokens (top-k sampling),
* keep the smallest set whose probability mass reaches p (nucleus/top-p).

The loop feeds the newly sampled token back into the model, which is why it
is called *autoregressive* generation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Penalise tokens that have already appeared in the sequence."""
    if penalty is None or penalty == 1.0:
        return logits
    for batch_index in range(logits.size(0)):
        unique_ids = torch.unique(generated_ids[batch_index])
        token_logits = logits[batch_index, unique_ids]
        logits[batch_index, unique_ids] = torch.where(
            token_logits > 0,
            token_logits / penalty,
            token_logits * penalty,
        )
    return logits


def filter_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k is None or top_k <= 0:
        return logits
    k = min(int(top_k), logits.size(-1))
    values, _ = torch.topk(logits, k, dim=-1)
    cutoff = values[..., -1, None]
    return logits.masked_fill(logits < cutoff, float("-inf"))


def filter_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus sampling: keep the smallest set with cumulative prob >= top_p."""
    if top_p is None or top_p >= 1.0 or top_p <= 0.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Mark tokens after the nucleus boundary for removal.  Shift right so the
    # first token that crosses the threshold is kept.
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False

    indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
    indices_to_remove.scatter_(1, sorted_indices, sorted_indices_to_remove)
    return logits.masked_fill(indices_to_remove, float("-inf"))


@torch.no_grad()
def generate(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    eos_token_id: Optional[int] = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """
    Parameters
    ----------
    model:
        A :class:`model.gpt.GPT` instance.
    idx:
        ``(B, T)`` prompt token ids.
    max_new_tokens:
        Maximum number of tokens to append.

    Returns
    -------
    ``(B, T + generated)`` token ids, including the prompt.
    """
    model.eval()
    block_size = model.config.block_size
    prompt_len = idx.size(1)
    finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)

    forward_cached = getattr(model, "forward_cached", None)
    use_cache = bool(use_cache and forward_cached is not None and prompt_len <= block_size)
    past = None
    logits = None
    if use_cache:
        cached_logits, past = forward_cached(idx, start_pos=0)
        logits = cached_logits[:, -1, :]

    for _ in range(int(max_new_tokens)):
        if logits is None:
            idx_cond = idx[:, -block_size:]
            full_logits, _ = model(idx_cond)
            logits = full_logits[:, -1, :]

        logits = logits.clone()
        generated_ids = idx[:, prompt_len:]
        logits = apply_repetition_penalty(logits, generated_ids, repetition_penalty)

        if temperature is None or temperature <= 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / float(temperature)
            logits = filter_top_k(logits, top_k) if top_k else logits
            logits = filter_top_p(logits, top_p) if top_p else logits
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        if eos_token_id is not None:
            finished = finished | (next_token.squeeze(-1) == eos_token_id)
            next_token = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(next_token, eos_token_id),
                next_token,
            )
        idx = torch.cat((idx, next_token), dim=1)

        if bool(finished.all()):
            break

        if use_cache:
            if idx.size(1) > block_size:
                use_cache = False
                past = None
                logits = None
            else:
                cached_logits, past = forward_cached(
                    next_token,
                    past_key_values=past,
                    start_pos=idx.size(1) - 1,
                )
                logits = cached_logits[:, -1, :]
        else:
            logits = None

    return idx
