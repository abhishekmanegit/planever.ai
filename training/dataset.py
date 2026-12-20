"""PyTorch datasets for pretraining and instruction fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from model.tokenizer import BPETokenizer


class PretrainDataset(Dataset):
    """Random next-token-prediction windows over a tokenized corpus.

    Each item is ``(x, y)`` where ``y`` is ``x`` shifted one position to the
    left.  The model learns ``P(token[t+1] | token[0..t])``.
    """

    def __init__(
        self,
        data_path: str | Path,
        block_size: int,
        dtype: str = "uint16",
        stride: int | None = None,
    ) -> None:
        self.data = np.memmap(data_path, dtype=np.dtype(dtype), mode="r")
        self.block_size = block_size
        self.stride = stride or block_size
        if len(self.data) <= block_size:
            raise ValueError(
                f"Dataset {data_path} has {len(self.data)} tokens, which is not "
                f"longer than block_size={block_size}"
            )

    def __len__(self) -> int:
        return max(0, (len(self.data) - self.block_size - 1) // self.stride + 1)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = index * self.stride
        chunk = self.data[start:start + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1].copy())
        y = torch.from_numpy(chunk[1:].copy())
        return x, y


class SFTDataset(Dataset):
    """Instruction-response examples with prompt tokens masked from the loss."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: BPETokenizer,
        max_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples: List[Dict[str, str]] = []

        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"SFT file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                instruction = row.get("instruction", "").strip()
                response = row.get("response", "").strip()
                if not instruction or not response:
                    continue
                input_ids, labels = tokenizer.format_sft_example(
                    instruction, response, max_length=max_length
                )
                if not any(label != -100 for label in labels):
                    continue
                self.examples.append(
                    {
                        "input_ids": input_ids,
                        "labels": labels,
                    }
                )
        if not self.examples:
            raise RuntimeError(f"No usable SFT examples in {path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        example = self.examples[index]
        input_ids = example["input_ids"][:-1]
        labels = example["labels"][1:]
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


def collate_sft(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch of variable-length instruction examples."""
    max_len = max(int(x.size(0)) for x, _ in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for row, (x, y) in enumerate(batch):
        length = int(x.size(0))
        input_ids[row, :length] = x
        labels[row, :length] = y
    return input_ids, labels


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: str | torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample random contiguous windows from a memmapped token array."""
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError("Token array is too short for the requested block_size")
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack(
        [
            torch.from_numpy(data[i:i + block_size].astype(np.int64))
            for i in starts.tolist()
        ]
    )
    y = torch.stack(
        [
            torch.from_numpy(data[i + 1:i + block_size + 1].astype(np.int64))
            for i in starts.tolist()
        ]
    )
    return x.to(device), y.to(device)
