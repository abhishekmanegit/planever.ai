"""Chat with the locally trained AbhiAI model from the terminal.

No external API is used.  The script loads our own checkpoint and tokenizer
and performs autoregressive generation on the local machine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model.config import model_config_from_dict, resolve_device
from model.gpt import GPT
from model.paths import default_checkpoint_dir, default_tokenizer_path
from model.tokenizer import BPETokenizer


def pick_checkpoint() -> str:
    root = default_checkpoint_dir()
    candidates = [
        root / "sft" / "ckpt_final.pt",
        root / "sft" / "ckpt_best.pt",
        root / "ckpt_final.pt",
        root / "ckpt_best.pt",
        root / "ckpt_latest.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "No checkpoint found. Run scripts/train_model.py first."
    )


def build_prompt(tokenizer: BPETokenizer, user_text: str, is_sft: bool) -> list[int]:
    if is_sft:
        return tokenizer.encode(
            tokenizer.format_chat_prompt(user_text), parse_special=True
        )
    return tokenizer.encode(user_text, parse_special=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AbhiAI locally")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or pick_checkpoint()
    tokenizer_path = args.tokenizer or str(default_tokenizer_path())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    is_sft = checkpoint.get("stage") in {"sft", "dpo"}
    model_config = model_config_from_dict(checkpoint["config"])
    tokenizer = BPETokenizer.load(tokenizer_path)
    model_config.vocab_size = tokenizer.vocab_size

    device = torch.device(resolve_device(args.device))
    model = GPT(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"AbhiAI | {checkpoint_path} | {model.num_parameters():,} parameters | {device}")
    print("This is a small, locally trained model; answers may be imperfect.\n")

    def respond(user_text: str) -> str:
        ids = build_prompt(tokenizer, user_text, is_sft)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=tokenizer.end_id if is_sft else tokenizer.eos_id,
        )
        return tokenizer.decode(out[0, len(ids):].tolist()).strip()

    if args.prompt:
        print(respond(args.prompt))
        return

    print("Type 'exit' to quit.")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            break
        print(f"AbhiAI: {respond(user_text)}\n")


if __name__ == "__main__":
    main()
