"""Pretrain AbhiAI with next-token prediction.

Run:
    python -m training.pretrain --config configs/model_config.yaml

The objective is standard causal language modelling: for every position t,
predict token t+1 from tokens 0..t.  Loss is cross-entropy over the
vocabulary, and the model is optimised with AdamW.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from model.config import load_config, resolve_device, save_config
from model.gpt import GPT
from model.tokenizer import BPETokenizer
from training.dataset import get_batch
from training.utils import (
    append_metrics,
    configure_cpu_threads,
    estimate_pretrain_loss,
    format_params,
    get_lr,
    save_training_checkpoint,
    set_seed,
    write_status,
)


DEFAULT_PROMPTS = [
    "Data structures and algorithms are",
    "In Java, polymorphism allows",
    "A database index is",
]


def _sample(
    model: GPT,
    tokenizer: BPETokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 80,
) -> str:
    ids = tokenizer.encode(prompt, parse_special=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.1,
        eos_token_id=tokenizer.eos_id,
    )
    return tokenizer.decode(out[0, len(ids):].tolist())


def train(
    config_path: str = "configs/model_config.yaml",
    tokenizer_path: str | None = None,
    data_dir: str | None = None,
    out_dir: str | None = None,
    max_steps: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    resume: bool = False,
    seed: int | None = None,
    init_from: str | None = None,
    stop_at_step: int | None = None,
) -> Path:
    config = load_config(config_path)
    training = config.training
    data_dir = Path(data_dir or config.data.processed_dir)
    tokenizer_path = Path(tokenizer_path or data_dir / "tokenizer.json")

    if max_steps is not None:
        training.max_steps = max_steps
    if batch_size is not None:
        training.batch_size = batch_size
    if device is not None:
        training.device = device
    if seed is not None:
        training.seed = seed
    if resume:
        training.resume = True

    out_dir = Path(out_dir or training.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = BPETokenizer.load(tokenizer_path)
    config.model.vocab_size = tokenizer.vocab_size

    set_seed(training.seed)
    torch_device = torch.device(resolve_device(training.device))
    if torch_device.type == "cpu":
        threads = configure_cpu_threads()
        print(
            f"CPU threads: {threads} (set ABHIAI_THREADS to override; "
            "leave headroom for the rest of the system)"
        )

    dtype = np.uint16
    metadata_path = data_dir / "metadata.json"
    if metadata_path.exists():
        import json

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        dtype = np.dtype(metadata.get("dtype", "uint16"))

    train_data = np.memmap(data_dir / "train.bin", dtype=dtype, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=dtype, mode="r")
    if len(train_data) <= config.model.block_size:
        raise RuntimeError(
            f"Training data has only {len(train_data)} tokens; "
            f"block_size={config.model.block_size} is too large."
        )

    model = GPT(config.model).to(torch_device)
    optimizer = model.configure_optimizer(
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        betas=(training.beta1, training.beta2),
    )

    start_step = 0
    best_val_loss = float("inf")
    latest_path = out_dir / "ckpt_latest.pt"
    if init_from and not training.resume:
        init_checkpoint = torch.load(
            init_from, map_location=torch_device, weights_only=False
        )
        model.load_state_dict(init_checkpoint["model_state_dict"])
        print(f"Initialised weights from {init_from} (fresh optimizer and schedule)")
    if training.resume and latest_path.exists():
        checkpoint = torch.load(latest_path, map_location=torch_device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = int(checkpoint.get("step", 0))
        best_val_loss = float(checkpoint.get("best_val_loss", best_val_loss))
        print(f"Resumed from {latest_path} at step {start_step}")

    end_step = (
        training.max_steps
        if stop_at_step is None
        else min(training.max_steps, stop_at_step)
    )
    if end_step <= start_step:
        raise ValueError(
            f"--stop-at-step ({end_step}) must be greater than the resume "
            f"step ({start_step})."
        )

    save_config(config, out_dir / "config.yaml")
    if tokenizer_path.exists():
        import shutil

        shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")

    metrics_path = out_dir / "metrics.jsonl"
    status_path = out_dir / "training_status.json"
    tokens_per_step = (
        training.batch_size * training.grad_accum_steps * config.model.block_size
    )

    print(
        f"Device: {torch_device} | Parameters: {format_params(model.num_parameters())} "
        f"| Tokens: {len(train_data):,} train / {len(val_data):,} val"
    )
    print(
        f"Batch: {training.batch_size} x {training.grad_accum_steps} grad-accum "
        f"x {config.model.block_size} tokens = {tokens_per_step:,} tokens/step"
    )

    write_status(
        status_path,
        {
            "status": "running",
            "stage": "pretrain",
            "current_step": start_step,
            "max_steps": training.max_steps,
            "tokens_seen": start_step * tokens_per_step,
            "parameters": model.num_parameters(),
            "device": str(torch_device),
        },
    )

    model.train()
    run_start = time.time()
    train_loss = float("nan")
    val_loss = float("nan")
    step = start_step - 1

    try:
        for step in range(start_step, end_step):
            step_start = time.time()
            lr = get_lr(
                step=step,
                max_steps=training.max_steps,
                learning_rate=training.learning_rate,
                min_lr=training.min_lr,
                warmup_steps=training.warmup_steps,
                schedule=training.lr_schedule,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accumulated = 0.0
            for _ in range(training.grad_accum_steps):
                x, y = get_batch(
                    train_data,
                    training.batch_size,
                    config.model.block_size,
                    torch_device,
                )
                _, loss = model(x, y)
                (loss / training.grad_accum_steps).backward()
                accumulated += float(loss.detach())

            if training.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), training.grad_clip)
            optimizer.step()

            train_loss = accumulated / training.grad_accum_steps
            step_time = time.time() - step_start

            if step % training.log_interval == 0:
                tokens_seen = (step + 1) * tokens_per_step
                print(
                    f"step {step:5d}/{training.max_steps} | "
                    f"loss {train_loss:.4f} | ppl {math.exp(min(train_loss, 20)):8.2f} | "
                    f"lr {lr:.2e} | {step_time:.2f}s | "
                    f"tokens {tokens_seen:,}"
                )

            if step % training.eval_interval == 0 or step == end_step - 1:
                val_loss = estimate_pretrain_loss(
                    model,
                    val_data,
                    training.batch_size,
                    config.model.block_size,
                    training.eval_steps,
                    torch_device,
                )
                val_ppl = math.exp(min(val_loss, 20))
                elapsed = time.time() - run_start
                metrics = {
                    "stage": "pretrain",
                    "step": step,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "train_ppl": round(math.exp(min(train_loss, 20)), 4),
                    "val_ppl": round(val_ppl, 4),
                    "lr": lr,
                    "tokens_seen": (step + 1) * tokens_per_step,
                    "elapsed_sec": round(elapsed, 2),
                    "parameters": model.num_parameters(),
                }
                append_metrics(metrics_path, metrics)
                print(
                    f"  eval: val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f} "
                    f"| elapsed {elapsed / 60:.1f} min"
                )

                extra = {
                    "stage": "pretrain",
                    "best_val_loss": min(best_val_loss, val_loss),
                    "metrics": metrics,
                    "tokenizer_vocab_size": tokenizer.vocab_size,
                }
                save_training_checkpoint(
                    latest_path, model, optimizer, config, step + 1, tokenizer_path, extra
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_training_checkpoint(
                        out_dir / "ckpt_best.pt",
                        model,
                        optimizer,
                        config,
                        step + 1,
                        tokenizer_path,
                        extra,
                    )

                write_status(
                    status_path,
                    {
                        "status": "running",
                        "stage": "pretrain",
                        "current_step": step + 1,
                        "max_steps": training.max_steps,
                        "train_loss": round(train_loss, 6),
                        "val_loss": round(val_loss, 6),
                        "val_ppl": round(val_ppl, 4),
                        "tokens_seen": (step + 1) * tokens_per_step,
                        "elapsed_sec": round(elapsed, 2),
                        "parameters": model.num_parameters(),
                        "device": str(torch_device),
                    },
                )

            if training.sample_interval > 0 and step > 0 and step % training.sample_interval == 0:
                model.eval()
                prompt = DEFAULT_PROMPTS[(step // training.sample_interval) % len(DEFAULT_PROMPTS)]
                sample = _sample(model, tokenizer, prompt, torch_device)
                print(f"  sample [{prompt!r}]: {sample[:300]!r}")
                model.train()

    except KeyboardInterrupt:
        print("\nInterrupted; saving checkpoint...")
        save_training_checkpoint(
            latest_path,
            model,
            optimizer,
            config,
            step + 1,
            tokenizer_path,
            {"stage": "pretrain", "interrupted": True},
        )
        write_status(
            status_path,
            {
                "status": "interrupted",
                "stage": "pretrain",
                "current_step": step + 1,
                "max_steps": training.max_steps,
            },
        )
        raise

    if end_step < training.max_steps:
        write_status(
            status_path,
            {
                "status": "paused",
                "stage": "pretrain",
                "current_step": end_step,
                "max_steps": training.max_steps,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6) if not math.isnan(val_loss) else None,
                "val_ppl": (
                    round(math.exp(min(val_loss, 20)), 4)
                    if not math.isnan(val_loss)
                    else None
                ),
                "parameters": model.num_parameters(),
                "device": str(torch_device),
            },
        )
        print(
            f"Paused at step {end_step}/{training.max_steps}. "
            "Resume with --resume."
        )
        return latest_path

    final_path = out_dir / "ckpt_final.pt"
    final_metrics = {
        "stage": "pretrain",
        "step": training.max_steps,
        "train_loss": round(train_loss, 6),
        "val_loss": round(val_loss, 6) if not math.isnan(val_loss) else None,
        "val_ppl": round(math.exp(min(val_loss, 20)), 4) if not math.isnan(val_loss) else None,
        "parameters": model.num_parameters(),
        "elapsed_sec": round(time.time() - run_start, 2),
    }
    save_training_checkpoint(
        final_path,
        model,
        optimizer,
        config,
        training.max_steps,
        tokenizer_path,
        {"stage": "pretrain", "best_val_loss": best_val_loss, "metrics": final_metrics},
    )
    write_status(
        status_path,
        {
            "status": "completed",
            "stage": "pretrain",
            "current_step": training.max_steps,
            "max_steps": training.max_steps,
            "train_loss": round(train_loss, 6),
            "val_loss": final_metrics["val_loss"],
            "val_ppl": final_metrics["val_ppl"],
            "parameters": model.num_parameters(),
            "device": str(torch_device),
        },
    )
    print(f"Done. Final checkpoint: {final_path}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain AbhiAI")
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--init-from",
        default=None,
        help="Load these weights and start a fresh optimizer/schedule.",
    )
    parser.add_argument(
        "--stop-at-step",
        type=int,
        default=None,
        help="Pause after this step while keeping the full LR schedule.",
    )
    args = parser.parse_args()

    train(
        config_path=args.config,
        tokenizer_path=args.tokenizer,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        device=args.device,
        resume=args.resume,
        seed=args.seed,
        init_from=args.init_from,
        stop_at_step=args.stop_at_step,
    )


if __name__ == "__main__":
    main()
