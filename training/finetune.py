"""Supervised fine-tuning (SFT) of our own pretrained AbhiAI model.

Pretraining teaches the model the statistical structure of text.  SFT then
teaches it the *chat format*: given a user instruction, produce an assistant
answer.  The loss is masked so the model is only rewarded for the answer
tokens, not for reproducing the user's question.

This is still our own model: the starting weights come from
``training/checkpoints/ckpt_final.pt`` or ``ckpt_best.pt``, never from an
external pretrained LLM.
"""

from __future__ import annotations

import argparse
import itertools
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.config import load_config, model_config_from_dict, resolve_device, save_config
from model.gpt import GPT
from model.tokenizer import BPETokenizer
from training.dataset import SFTDataset, collate_sft
from training.utils import (
    append_metrics,
    configure_cpu_threads,
    estimate_sft_loss,
    format_params,
    get_lr,
    save_training_checkpoint,
    set_seed,
    write_status,
)


SAMPLE_INSTRUCTION = "What is polymorphism in Java?"


def _chat_sample(
    model: GPT,
    tokenizer: BPETokenizer,
    instruction: str,
    device: torch.device,
    max_new_tokens: int = 120,
) -> str:
    prompt = tokenizer.format_chat_prompt(instruction)
    ids = tokenizer.encode(prompt, parse_special=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.1,
        eos_token_id=tokenizer.end_id,
    )
    return tokenizer.decode(out[0, len(ids):].tolist())


def finetune(
    config_path: str = "configs/model_config.yaml",
    checkpoint_path: str | None = None,
    tokenizer_path: str | None = None,
    train_file: str | None = None,
    val_file: str | None = None,
    out_dir: str | None = None,
    max_steps: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    resume: bool = False,
) -> Path:
    config = load_config(config_path)
    sft = config.sft

    if max_steps is not None:
        sft.max_steps = max_steps
    if batch_size is not None:
        sft.batch_size = batch_size
    if device is not None:
        sft.device = device
    if resume:
        sft.resume = True
    if train_file:
        sft.train_file = train_file
    if val_file:
        sft.val_file = val_file

    out_dir = Path(out_dir or sft.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(config.data.processed_dir)
    tokenizer_path = Path(tokenizer_path or data_dir / "tokenizer.json")
    checkpoint_path = Path(
        checkpoint_path or Path(config.training.checkpoint_dir) / "ckpt_final.pt"
    )

    tokenizer = BPETokenizer.load(tokenizer_path)
    set_seed(sft.seed)
    torch_device = torch.device(resolve_device(sft.device))
    if torch_device.type == "cpu":
        threads = configure_cpu_threads()
        print(f"CPU threads: {threads}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {checkpoint_path}. "
            "Run pretraining first; SFT never starts from external weights."
        )

    checkpoint = torch.load(checkpoint_path, map_location=torch_device, weights_only=False)
    model_config = model_config_from_dict(checkpoint["config"])
    model_config.vocab_size = tokenizer.vocab_size
    model = GPT(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(torch_device)

    optimizer = model.configure_optimizer(
        learning_rate=sft.learning_rate,
        weight_decay=sft.weight_decay,
        betas=(0.9, 0.95),
    )

    train_dataset = SFTDataset(sft.train_file, tokenizer, model_config.block_size)
    val_dataset = SFTDataset(sft.val_file, tokenizer, model_config.block_size)
    collate = lambda batch: collate_sft(batch, tokenizer.pad_id)  # noqa: E731
    train_loader = DataLoader(
        train_dataset,
        batch_size=sft.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=sft.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    start_step = 0
    best_val_loss = float("inf")
    latest_path = out_dir / "ckpt_latest.pt"
    if sft.resume and latest_path.exists():
        resume_checkpoint = torch.load(
            latest_path, map_location=torch_device, weights_only=False
        )
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        start_step = int(resume_checkpoint.get("step", 0))
        best_val_loss = float(resume_checkpoint.get("best_val_loss", best_val_loss))
        print(f"Resumed SFT from {latest_path} at step {start_step}")

    save_config(config, out_dir / "config.yaml")
    import shutil

    shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")
    shutil.copy2(checkpoint_path, out_dir / "base_pretrained.pt")

    metrics_path = out_dir / "metrics.jsonl"
    status_path = out_dir / "training_status.json"

    print(
        f"Device: {torch_device} | Parameters: {format_params(model.num_parameters())}\n"
        f"SFT train examples: {len(train_dataset)} | val examples: {len(val_dataset)}\n"
        f"Base checkpoint: {checkpoint_path}"
    )

    write_status(
        status_path,
        {
            "status": "running",
            "stage": "sft",
            "current_step": start_step,
            "max_steps": sft.max_steps,
            "parameters": model.num_parameters(),
            "device": str(torch_device),
            "base_checkpoint": str(checkpoint_path),
        },
    )

    model.train()
    train_iterator = iter(itertools.cycle(train_loader))
    run_start = time.time()
    train_loss = float("nan")
    val_loss = float("nan")
    step = start_step - 1

    try:
        for step in range(start_step, sft.max_steps):
            step_start = time.time()
            lr = get_lr(
                step=step,
                max_steps=sft.max_steps,
                learning_rate=sft.learning_rate,
                min_lr=sft.min_lr,
                warmup_steps=sft.warmup_steps,
                schedule="cosine",
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accumulated = 0.0
            for _ in range(sft.grad_accum_steps):
                x, y = next(train_iterator)
                x, y = x.to(torch_device), y.to(torch_device)
                _, loss = model(x, y)
                (loss / sft.grad_accum_steps).backward()
                accumulated += float(loss.detach())

            if sft.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), sft.grad_clip)
            optimizer.step()

            train_loss = accumulated / sft.grad_accum_steps
            if step % sft.log_interval == 0:
                print(
                    f"step {step:5d}/{sft.max_steps} | loss {train_loss:.4f} | "
                    f"lr {lr:.2e} | {time.time() - step_start:.2f}s"
                )

            if step % sft.eval_interval == 0 or step == sft.max_steps - 1:
                val_loss = estimate_sft_loss(
                    model, val_loader, sft.eval_steps, torch_device
                )
                val_ppl = math.exp(min(val_loss, 20))
                elapsed = time.time() - run_start
                metrics = {
                    "stage": "sft",
                    "step": step,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "train_ppl": round(math.exp(min(train_loss, 20)), 4),
                    "val_ppl": round(val_ppl, 4),
                    "lr": lr,
                    "elapsed_sec": round(elapsed, 2),
                    "parameters": model.num_parameters(),
                }
                append_metrics(metrics_path, metrics)
                print(
                    f"  eval: val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f} "
                    f"| elapsed {elapsed / 60:.1f} min"
                )

                extra = {
                    "stage": "sft",
                    "best_val_loss": min(best_val_loss, val_loss),
                    "metrics": metrics,
                    "base_checkpoint": str(checkpoint_path),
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
                        "stage": "sft",
                        "current_step": step + 1,
                        "max_steps": sft.max_steps,
                        "train_loss": round(train_loss, 6),
                        "val_loss": round(val_loss, 6),
                        "val_ppl": round(val_ppl, 4),
                        "elapsed_sec": round(elapsed, 2),
                        "parameters": model.num_parameters(),
                        "device": str(torch_device),
                        "base_checkpoint": str(checkpoint_path),
                    },
                )

                model.eval()
                sample = _chat_sample(model, tokenizer, SAMPLE_INSTRUCTION, torch_device)
                print(f"  chat sample: {sample[:300]!r}")
                model.train()

    except KeyboardInterrupt:
        print("\nInterrupted; saving SFT checkpoint...")
        save_training_checkpoint(
            latest_path,
            model,
            optimizer,
            config,
            step + 1,
            tokenizer_path,
            {"stage": "sft", "interrupted": True, "base_checkpoint": str(checkpoint_path)},
        )
        write_status(
            status_path,
            {
                "status": "interrupted",
                "stage": "sft",
                "current_step": step + 1,
                "max_steps": sft.max_steps,
            },
        )
        raise

    final_path = out_dir / "ckpt_final.pt"
    final_metrics = {
        "stage": "sft",
        "step": sft.max_steps,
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
        sft.max_steps,
        tokenizer_path,
        {"stage": "sft", "best_val_loss": best_val_loss, "metrics": final_metrics},
    )
    write_status(
        status_path,
        {
            "status": "completed",
            "stage": "sft",
            "current_step": sft.max_steps,
            "max_steps": sft.max_steps,
            "train_loss": round(train_loss, 6),
            "val_loss": final_metrics["val_loss"],
            "val_ppl": final_metrics["val_ppl"],
            "parameters": model.num_parameters(),
            "device": str(torch_device),
            "base_checkpoint": str(checkpoint_path),
        },
    )
    print(f"Done. Final SFT checkpoint: {final_path}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised fine-tuning for AbhiAI")
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    finetune(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        train_file=args.train_file,
        val_file=args.val_file,
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
