"""Evaluate a DPO checkpoint against its frozen SFT reference.

Reports held-out DPO loss, preference accuracy, and mean margin.  It can also
generate a few sample answers so style changes are visible before deployment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import model_config_from_dict, resolve_device
from model.gpt import GPT
from model.paths import default_processed_dir, default_tokenizer_path
from model.tokenizer import BPETokenizer
from training.preference import (
    PreferenceDataset,
    collate_preference,
    evaluate_preference,
)

SAMPLE_PROMPTS = [
    "What is an API?",
    "Can you help me debug this error?",
    "What is my name?",
    "Are you sure?",
    "Explain recursion simply.",
    "I'm frustrated because this still doesn't work.",
]


def _load_model(path: Path, tokenizer: BPETokenizer, device: torch.device) -> GPT:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = model_config_from_dict(checkpoint["config"])
    config.vocab_size = tokenizer.vocab_size
    model = GPT(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def _generate(model: GPT, tokenizer: BPETokenizer, prompt: str, device: torch.device) -> str:
    ids = tokenizer.encode(tokenizer.format_chat_prompt(prompt), parse_special=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=120,
        temperature=0.0,
        top_k=None,
        top_p=None,
        repetition_penalty=1.2,
        eos_token_id=tokenizer.end_id,
    )
    return tokenizer.decode(out[0, len(ids) :].tolist()).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home() / ".abhiai/checkpoints/dpo/ckpt_final.pt",
    )
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=default_tokenizer_path())
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=default_processed_dir() / "preference_val.jsonl",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--no-length-normalize", action="store_true")
    parser.add_argument("--show-samples", action="store_true")
    args = parser.parse_args()

    device = torch.device(resolve_device(args.device))
    tokenizer = BPETokenizer.load(args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    reference_path = args.reference
    if reference_path is None:
        raw = checkpoint.get("base_checkpoint")
        reference_path = Path(raw) if raw else None
    if reference_path is None:
        reference_path = Path.home() / ".abhiai/checkpoints/sft/ckpt_final.pt"

    policy = _load_model(args.checkpoint, tokenizer, device)
    reference = _load_model(Path(reference_path), tokenizer, device)
    dataset = PreferenceDataset(args.eval_file, tokenizer, 256)
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=lambda batch: collate_preference(batch, tokenizer.pad_id),
        num_workers=0,
    )
    beta = args.beta if args.beta is not None else float(checkpoint.get("beta", 0.5))
    length_normalize = (
        False
        if args.no_length_normalize
        else bool(checkpoint.get("length_normalize", True))
    )
    metrics = evaluate_preference(
        policy,
        reference,
        loader,
        device,
        beta,
        length_normalize,
    )
    payload = {
        "checkpoint": str(args.checkpoint),
        "reference": str(reference_path),
        "eval_file": str(args.eval_file),
        "pairs": len(dataset),
        "metrics": metrics,
    }

    if args.show_samples:
        payload["samples"] = [
            {
                "instruction": prompt,
                "response": _generate(policy, tokenizer, prompt, device),
            }
            for prompt in SAMPLE_PROMPTS
        ]

    out = args.out or args.checkpoint.parent / "preference_eval.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Pairs: {len(dataset)} | loss {metrics['loss']:.4f} | "
        f"preference accuracy {metrics['accuracy']:.3f} | "
        f"margin {metrics['margin']:.4f}"
    )
    if args.show_samples:
        for sample in payload.get("samples", []):
            print(f"\nPROMPT: {sample['instruction']}\n{sample['response'][:500]}")
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
