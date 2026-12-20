"""Shared training utilities: seeding, schedules, metrics, checkpoints."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch


def configure_cpu_threads() -> int:
    """Limit CPU threads so long training runs leave the machine responsive.

    ``ABHIAI_THREADS`` overrides the default, which is two fewer than the
    available cores (e.g. 6 of 8).  Keeping inter-op threads at one also
    avoids oversubscription on small machines.
    """
    raw = os.environ.get("ABHIAI_THREADS")
    if raw:
        threads = max(1, int(raw))
    else:
        threads = max(1, (os.cpu_count() or 8) - 2)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return threads


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(
    step: int,
    max_steps: int,
    learning_rate: float,
    min_lr: float,
    warmup_steps: int,
    schedule: str = "cosine",
) -> float:
    """Linear warmup followed by cosine (or linear/constant) decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    if schedule == "constant":
        return learning_rate
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    if schedule == "linear":
        return learning_rate + (min_lr - learning_rate) * progress
    # cosine
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (learning_rate - min_lr)


def append_metrics(
    metrics_path: Path,
    metrics: Dict[str, float | int | str],
) -> None:
    """Append one record to a JSON-lines metrics file and rewrite CSV."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")

    rows: List[dict] = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with metrics_path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def write_status(status_path: Path, status: dict) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")


def save_training_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config,
    step: int,
    tokenizer_path: Optional[Path],
    extra: Optional[dict] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    config_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    if "model" in config_dict and isinstance(config_dict["model"], dict):
        model_config_dict = config_dict["model"]
        app_config_dict = config_dict
    else:
        model_config_dict = config_dict
        app_config_dict = None

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": model_config_dict,
        "step": int(step),
    }
    if app_config_dict is not None:
        payload["app_config"] = app_config_dict
    if tokenizer_path is not None:
        payload["tokenizer_path"] = str(tokenizer_path)
        if tokenizer_path.exists():
            shutil.copy2(tokenizer_path, path.parent / "tokenizer.json")
    if extra:
        payload.update(extra)
    torch.save(payload, path)


@torch.no_grad()
def estimate_pretrain_loss(
    model: torch.nn.Module,
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    eval_steps: int,
    device: torch.device,
) -> float:
    from .dataset import get_batch

    model.eval()
    losses = []
    for _ in range(eval_steps):
        x, y = get_batch(data, batch_size, block_size, device)
        _, loss = model(x, y)
        losses.append(float(loss.detach()))
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def estimate_sft_loss(
    model: torch.nn.Module,
    loader,
    eval_steps: int,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    for step, (x, y) in enumerate(loader):
        if step >= eval_steps:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(float(loss.detach()))
    model.train()
    return sum(losses) / max(1, len(losses))


def format_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)
