"""Lightweight direct preference optimisation (DPO) for AbhiAI.

The policy starts from our SFT checkpoint.  A frozen copy of that checkpoint
is the reference model, so no reward model, external judge, or hosted LLM is
used.  Preference pairs come from ``scripts/build_preference_data.py`` or a
human-curated JSONL file.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.config import load_config, model_config_from_dict, resolve_device, save_config
from model.gpt import GPT
from model.tokenizer import BPETokenizer
from training.preference import (
    PreferenceDataset,
    collate_preference,
    dpo_loss,
    evaluate_preference,
    sequence_logprobs,
)
from training.utils import (
    append_metrics,
    configure_cpu_threads,
    format_params,
    get_lr,
    save_training_checkpoint,
    set_seed,
    write_status,
)


def train_dpo(
    config_path: str = "configs/model_config.yaml",
    checkpoint_path: str | None = None,
    tokenizer_path: str | None = None,
    train_file: str | None = None,
    val_file: str | None = None,
    out_dir: str | None = None,
    max_steps: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    beta: float | None = None,
    device: str | None = None,
    resume: bool = False,
) -> Path:
    config = load_config(config_path)
    pref = config.preference

    if max_steps is not None:
        pref.max_steps = max_steps
    if batch_size is not None:
        pref.batch_size = batch_size
    if learning_rate is not None:
        pref.learning_rate = learning_rate
    if beta is not None:
        pref.beta = beta
    if device is not None:
        pref.device = device
    if resume:
        pref.resume = True
    if train_file:
        pref.train_file = train_file
    if val_file:
        pref.val_file = val_file

    out_dir = Path(out_dir or pref.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(config.data.processed_dir)
    tokenizer_path = Path(tokenizer_path or data_dir / "tokenizer.json")
    checkpoint_path = Path(
        checkpoint_path
        or Path(config.training.checkpoint_dir) / "sft" / "ckpt_final.pt"
    )

    tokenizer = BPETokenizer.load(tokenizer_path)
    set_seed(pref.seed)
    torch_device = torch.device(resolve_device(pref.device))
    if torch_device.type == "cpu":
        threads = configure_cpu_threads()
        print(f"CPU threads: {threads}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"SFT checkpoint not found: {checkpoint_path}. "
            "DPO starts from our own SFT weights, never external weights."
        )

    checkpoint = torch.load(checkpoint_path, map_location=torch_device, weights_only=False)
    model_config = model_config_from_dict(checkpoint["config"])
    model_config.vocab_size = tokenizer.vocab_size
    model = GPT(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(torch_device)

    reference_model = copy.deepcopy(model)
    reference_model.to(torch_device)
    reference_model.eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)

    optimizer = model.configure_optimizer(
        learning_rate=pref.learning_rate,
        weight_decay=pref.weight_decay,
        betas=(0.9, 0.95),
    )

    train_dataset = PreferenceDataset(
        pref.train_file, tokenizer, model_config.block_size
    )
    val_dataset = PreferenceDataset(pref.val_file, tokenizer, model_config.block_size)
    collate = lambda batch: collate_preference(batch, tokenizer.pad_id)  # noqa: E731
    train_loader = DataLoader(
        train_dataset,
        batch_size=pref.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=pref.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    start_step = 0
    best_val_loss = float("inf")
    latest_path = out_dir / "ckpt_latest.pt"
    if pref.resume and latest_path.exists():
        resume_checkpoint = torch.load(
            latest_path, map_location=torch_device, weights_only=False
        )
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        start_step = int(resume_checkpoint.get("step", 0))
        best_val_loss = float(resume_checkpoint.get("best_val_loss", best_val_loss))
        print(f"Resumed DPO from {latest_path} at step {start_step}")

    save_config(config, out_dir / "config.yaml")
    import shutil

    shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")
    shutil.copy2(checkpoint_path, out_dir / "base_sft.pt")

    metrics_path = out_dir / "metrics.jsonl"
    status_path = out_dir / "training_status.json"
    print(
        f"Device: {torch_device} | Parameters: {format_params(model.num_parameters())}\n"
        f"DPO train pairs: {len(train_dataset)} | val pairs: {len(val_dataset)}\n"
        f"Base SFT checkpoint: {checkpoint_path}\n"
        f"beta={pref.beta} | length_normalize={pref.length_normalize}"
    )

    write_status(
        status_path,
        {
            "status": "running",
            "stage": "dpo",
            "current_step": start_step,
            "max_steps": pref.max_steps,
            "parameters": model.num_parameters(),
            "device": str(torch_device),
            "base_checkpoint": str(checkpoint_path),
        },
    )

    model.train()
    batch_iterator = itertools.cycle(train_loader)
    run_start = time.time()
    last_train_loss = float("nan")
    last_metrics: dict = {}
    step = start_step

    try:
        for step in range(start_step, pref.max_steps):
            lr = get_lr(
                step=step,
                max_steps=pref.max_steps,
                learning_rate=pref.learning_rate,
                min_lr=pref.min_lr,
                warmup_steps=pref.warmup_steps,
                schedule="cosine",
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            accumulated = 0.0
            accumulated_accuracy = 0.0
            for _ in range(pref.grad_accum_steps):
                chosen_x, chosen_y, rejected_x, rejected_y = next(batch_iterator)
                chosen_x = chosen_x.to(torch_device)
                chosen_y = chosen_y.to(torch_device)
                rejected_x = rejected_x.to(torch_device)
                rejected_y = rejected_y.to(torch_device)

                policy_chosen, _ = sequence_logprobs(
                    model, chosen_x, chosen_y, pref.length_normalize
                )
                policy_rejected, _ = sequence_logprobs(
                    model, rejected_x, rejected_y, pref.length_normalize
                )
                with torch.no_grad():
                    reference_chosen, _ = sequence_logprobs(
                        reference_model,
                        chosen_x,
                        chosen_y,
                        pref.length_normalize,
                    )
                    reference_rejected, _ = sequence_logprobs(
                        reference_model,
                        rejected_x,
                        rejected_y,
                        pref.length_normalize,
                    )
                loss, _, _, accuracy = dpo_loss(
                    policy_chosen,
                    policy_rejected,
                    reference_chosen,
                    reference_rejected,
                    pref.beta,
                )
                (loss / pref.grad_accum_steps).backward()
                accumulated += float(loss.detach())
                accumulated_accuracy += float(accuracy)

            if pref.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), pref.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            last_train_loss = accumulated / pref.grad_accum_steps
            train_accuracy = accumulated_accuracy / pref.grad_accum_steps
            if step % pref.log_interval == 0:
                print(
                    f"step {step:5d}/{pref.max_steps} | dpo loss {last_train_loss:.4f} "
                    f"| pref acc {train_accuracy:.3f} | lr {lr:.2e}"
                )

            if step % pref.eval_interval == 0 or step == pref.max_steps - 1:
                metrics = evaluate_preference(
                    model,
                    reference_model,
                    val_loader,
                    torch_device,
                    pref.beta,
                    pref.length_normalize,
                    max_batches=pref.eval_steps,
                )
                last_metrics = metrics
                extra = {
                    "stage": "dpo",
                    "base_checkpoint": str(checkpoint_path),
                    "beta": pref.beta,
                    "length_normalize": pref.length_normalize,
                    "best_val_loss": best_val_loss,
                    "val_preference": metrics,
                }
                if metrics["loss"] < best_val_loss:
                    best_val_loss = metrics["loss"]
                    save_training_checkpoint(
                        out_dir / "ckpt_best.pt",
                        model,
                        optimizer,
                        config,
                        step + 1,
                        tokenizer_path,
                        {**extra, "best_val_loss": best_val_loss},
                    )
                save_training_checkpoint(
                    latest_path,
                    model,
                    optimizer,
                    config,
                    step + 1,
                    tokenizer_path,
                    {**extra, "best_val_loss": best_val_loss},
                )
                append_metrics(
                    metrics_path,
                    {
                        "step": step + 1,
                        "train_loss": round(last_train_loss, 6),
                        "train_preference_accuracy": round(train_accuracy, 4),
                        "val_loss": round(metrics["loss"], 6),
                        "val_preference_accuracy": round(metrics["accuracy"], 4),
                        "val_margin": round(metrics["margin"], 6),
                        "learning_rate": lr,
                    },
                )
                write_status(
                    status_path,
                    {
                        "status": "running",
                        "stage": "dpo",
                        "current_step": step + 1,
                        "max_steps": pref.max_steps,
                        "train_loss": round(last_train_loss, 6),
                        "train_preference_accuracy": round(train_accuracy, 4),
                        "val_loss": round(metrics["loss"], 6),
                        "val_preference_accuracy": round(metrics["accuracy"], 4),
                        "val_margin": round(metrics["margin"], 6),
                        "elapsed_sec": round(time.time() - run_start, 2),
                        "parameters": model.num_parameters(),
                        "device": str(torch_device),
                        "base_checkpoint": str(checkpoint_path),
                    },
                )
                print(
                    f"  eval | loss {metrics['loss']:.4f} | "
                    f"acc {metrics['accuracy']:.3f} | margin {metrics['margin']:.4f}"
                )
                model.train()

    except KeyboardInterrupt:
        print("\nInterrupted; saving DPO checkpoint...")
        save_training_checkpoint(
            latest_path,
            model,
            optimizer,
            config,
            step + 1,
            tokenizer_path,
            {
                "stage": "dpo",
                "interrupted": True,
                "base_checkpoint": str(checkpoint_path),
                "beta": pref.beta,
                "length_normalize": pref.length_normalize,
                "best_val_loss": best_val_loss,
            },
        )
        write_status(
            status_path,
            {
                "status": "interrupted",
                "stage": "dpo",
                "current_step": step + 1,
                "max_steps": pref.max_steps,
            },
        )
        raise

    final_path = out_dir / "ckpt_final.pt"
    final_metrics = {
        "stage": "dpo",
        "step": pref.max_steps,
        "train_loss": round(last_train_loss, 6),
        "parameters": model.num_parameters(),
        "elapsed_sec": round(time.time() - run_start, 2),
        "beta": pref.beta,
        "length_normalize": pref.length_normalize,
        "val_preference": last_metrics,
    }
    save_training_checkpoint(
        final_path,
        model,
        optimizer,
        config,
        pref.max_steps,
        tokenizer_path,
        {
            "stage": "dpo",
            "base_checkpoint": str(checkpoint_path),
            "beta": pref.beta,
            "length_normalize": pref.length_normalize,
            "best_val_loss": best_val_loss,
            "metrics": final_metrics,
        },
    )
    write_status(
        status_path,
        {
            "status": "completed",
            "stage": "dpo",
            "current_step": pref.max_steps,
            "max_steps": pref.max_steps,
            "train_loss": final_metrics["train_loss"],
            "val_loss": last_metrics.get("loss"),
            "val_preference_accuracy": last_metrics.get("accuracy"),
            "val_margin": last_metrics.get("margin"),
            "parameters": model.num_parameters(),
            "device": str(torch_device),
            "base_checkpoint": str(checkpoint_path),
        },
    )
    print(f"Done. Final DPO checkpoint: {final_path}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct preference optimisation for AbhiAI")
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    train_dpo(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        train_file=args.train_file,
        val_file=args.val_file,
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        beta=args.beta,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
