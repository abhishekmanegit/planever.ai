"""Dataset, collation, and losses for direct preference optimisation (DPO).

Each training example is a prompt with two answers: ``chosen`` (what we want
the model to prefer) and ``rejected`` (what we want it to avoid).  DPO raises
the policy's relative log-probability of the chosen answer without needing a
reward model or external API.  The reference model is a frozen copy of the
starting SFT checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from model.tokenizer import BPETokenizer


class PreferenceDataset(Dataset):
    """Load ``instruction`` / ``chosen`` / ``rejected`` JSONL rows."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: BPETokenizer,
        max_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples: List[Dict[str, List[int]]] = []

        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"Preference file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                instruction = str(row.get("instruction", "")).strip()
                chosen = str(row.get("chosen", "")).strip()
                rejected = str(row.get("rejected", "")).strip()
                if not instruction or not chosen or not rejected or chosen == rejected:
                    continue

                chosen_ids, chosen_labels = tokenizer.format_sft_example(
                    instruction, chosen, max_length=max_length
                )
                rejected_ids, rejected_labels = tokenizer.format_sft_example(
                    instruction, rejected, max_length=max_length
                )
                if not any(label != -100 for label in chosen_labels):
                    continue
                if not any(label != -100 for label in rejected_labels):
                    continue

                self.examples.append(
                    {
                        "chosen_ids": chosen_ids,
                        "chosen_labels": chosen_labels,
                        "rejected_ids": rejected_ids,
                        "rejected_labels": rejected_labels,
                    }
                )
        if not self.examples:
            raise RuntimeError(f"No usable preference examples in {path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.examples[index]
        return (
            torch.tensor(row["chosen_ids"][:-1], dtype=torch.long),
            torch.tensor(row["chosen_labels"][1:], dtype=torch.long),
            torch.tensor(row["rejected_ids"][:-1], dtype=torch.long),
            torch.tensor(row["rejected_labels"][1:], dtype=torch.long),
        )


def collate_preference(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad chosen and rejected sequences to one common length."""
    max_len = max(
        max(int(chosen_x.size(0)), int(rejected_x.size(0)))
        for chosen_x, _, rejected_x, _ in batch
    )
    chosen_input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    chosen_labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    rejected_input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    rejected_labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

    for row, (chosen_x, chosen_y, rejected_x, rejected_y) in enumerate(batch):
        chosen_len = int(chosen_x.size(0))
        rejected_len = int(rejected_x.size(0))
        chosen_input_ids[row, :chosen_len] = chosen_x
        chosen_labels[row, :chosen_len] = chosen_y
        rejected_input_ids[row, :rejected_len] = rejected_x
        rejected_labels[row, :rejected_len] = rejected_y
    return chosen_input_ids, chosen_labels, rejected_input_ids, rejected_labels


def sequence_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    length_normalize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-example log P(labels | input_ids) and response lengths."""
    logits, _ = model(input_ids)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = labels.ne(-100)
    safe_labels = labels.masked_fill(~mask, 0)
    token_logprobs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logprobs = token_logprobs * mask
    sums = token_logprobs.sum(dim=1)
    lengths = mask.sum(dim=1).clamp(min=1)
    if length_normalize:
        return sums / lengths, lengths
    return sums, lengths


def dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    reference_chosen_logp: torch.Tensor,
    reference_rejected_logp: torch.Tensor,
    beta: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """DPO loss and diagnostics for one batch.

    Larger ``margin`` means the policy prefers the chosen answer more strongly
    than the frozen reference does.
    """
    chosen_reward = beta * (policy_chosen_logp - reference_chosen_logp)
    rejected_reward = beta * (policy_rejected_logp - reference_rejected_logp)
    margin = chosen_reward - rejected_reward
    loss = -F.logsigmoid(margin).mean()
    accuracy = (margin > 0).float().mean()
    return loss, chosen_reward.detach(), rejected_reward.detach(), accuracy.detach()


@torch.no_grad()
def evaluate_preference(
    model: torch.nn.Module,
    reference_model: torch.nn.Module,
    loader,
    device: torch.device,
    beta: float,
    length_normalize: bool,
    max_batches: int | None = None,
) -> Dict[str, float]:
    """Measure held-out DPO loss, preference accuracy, and mean margin."""
    model.eval()
    reference_model.eval()
    losses: List[float] = []
    accuracies: List[float] = []
    margins: List[float] = []

    for step, (chosen_x, chosen_y, rejected_x, rejected_y) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        chosen_x = chosen_x.to(device)
        chosen_y = chosen_y.to(device)
        rejected_x = rejected_x.to(device)
        rejected_y = rejected_y.to(device)

        policy_chosen, _ = sequence_logprobs(
            model, chosen_x, chosen_y, length_normalize
        )
        policy_rejected, _ = sequence_logprobs(
            model, rejected_x, rejected_y, length_normalize
        )
        reference_chosen, _ = sequence_logprobs(
            reference_model, chosen_x, chosen_y, length_normalize
        )
        reference_rejected, _ = sequence_logprobs(
            reference_model, rejected_x, rejected_y, length_normalize
        )
        loss, chosen_reward, rejected_reward, accuracy = dpo_loss(
            policy_chosen,
            policy_rejected,
            reference_chosen,
            reference_rejected,
            beta,
        )
        losses.append(float(loss))
        accuracies.append(float(accuracy))
        margins.append(float((chosen_reward - rejected_reward).mean()))

    return {
        "loss": sum(losses) / max(1, len(losses)),
        "accuracy": sum(accuracies) / max(1, len(accuracies)),
        "margin": sum(margins) / max(1, len(margins)),
    }
