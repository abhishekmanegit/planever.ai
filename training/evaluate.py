"""Evaluate a trained AbhiAI checkpoint: loss, perplexity, and samples."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from model.config import model_config_from_dict, resolve_device
from model.gpt import GPT
from model.paths import default_checkpoint_dir, default_tokenizer_path
from model.tokenizer import BPETokenizer
from training.dataset import get_batch


DEFAULT_PROMPTS = [
    "Data structures and algorithms are",
    "In Java, polymorphism allows",
    "A database index is",
    "Operating systems manage",
    "TCP provides reliable",
]


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | None = None,
    tokenizer_path: str | None = None,
    val_bin: str | None = None,
    block_size: int | None = None,
    batch_size: int = 8,
    eval_steps: int = 20,
    device: str = "auto",
    prompts: list[str] | None = None,
) -> dict:
    checkpoint_path = str(checkpoint_path or default_checkpoint_dir() / "ckpt_final.pt")
    tokenizer_path = str(tokenizer_path or default_tokenizer_path())
    val_bin = str(val_bin or Path(tokenizer_path).parent / "val.bin")
    torch_device = torch.device(resolve_device(device))
    checkpoint = torch.load(checkpoint_path, map_location=torch_device, weights_only=False)
    model_config = model_config_from_dict(checkpoint["config"])
    tokenizer = BPETokenizer.load(tokenizer_path)
    model_config.vocab_size = tokenizer.vocab_size
    block_size = block_size or model_config.block_size

    model = GPT(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(torch_device)
    model.eval()

    val_path = Path(val_bin)
    dtype = np.uint16
    metadata_path = val_path.parent / "metadata.json"
    if metadata_path.exists():
        import json

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        dtype = np.dtype(metadata.get("dtype", "uint16"))
    val_data = np.memmap(val_path, dtype=dtype, mode="r")
    losses = []
    for _ in range(eval_steps):
        x, y = get_batch(val_data, batch_size, block_size, torch_device)
        _, loss = model(x, y)
        losses.append(float(loss.detach()))
    mean_loss = sum(losses) / len(losses)
    perplexity = math.exp(min(mean_loss, 20))

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Parameters: {model.num_parameters():,}")
    print(f"Validation loss: {mean_loss:.4f}")
    print(f"Perplexity: {perplexity:.2f}")
    print("-" * 60)

    generated = {}
    for prompt in prompts or DEFAULT_PROMPTS:
        ids = tokenizer.encode(prompt, parse_special=True)
        x = torch.tensor([ids], dtype=torch.long, device=torch_device)
        out = model.generate(
            x,
            max_new_tokens=80,
            temperature=0.4,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_id,
        )
        text = tokenizer.decode(out[0].tolist())
        generated[prompt] = text
        print(f"PROMPT: {prompt}\n{text}\n")

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "parameters": model.num_parameters(),
        "samples": generated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AbhiAI")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--val-bin", default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prompt", action="append", default=None)
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        val_bin=args.val_bin,
        block_size=args.block_size,
        batch_size=args.batch_size,
        eval_steps=args.eval_steps,
        device=args.device,
        prompts=args.prompt,
    )


if __name__ == "__main__":
    main()
