"""Evaluate a chat checkpoint on a fixed prompt set.

The script reports lexical token-F1 against reference answers, exact match,
response length, and repetition.  Greedy decoding is used so repeated runs on
the same checkpoint are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import model_config_from_dict, resolve_device
from model.gpt import GPT
from model.paths import default_processed_dir
from model.tokenizer import BPETokenizer

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[^\s]")


def normalise(text: str) -> str:
    return " ".join(text.strip().lower().split())


def tokens(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def token_f1(prediction: str, reference: str) -> float:
    predicted = tokens(prediction)
    expected = tokens(reference)
    if not predicted or not expected:
        return 0.0
    from collections import Counter

    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> bool:
    return normalise(prediction) == normalise(reference)


def repetition_ratio(text: str, n: int = 4) -> float:
    words = tokens(text)
    if len(words) < n + 1:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


@torch.no_grad()
def run_eval(
    checkpoint_path: Path,
    tokenizer_path: Path,
    eval_path: Path,
    out_path: Path,
    device: str,
    max_new_tokens: int,
    repetition_penalty: float,
    show: int,
) -> Dict[str, object]:
    torch_device = torch.device(resolve_device(device))
    checkpoint = torch.load(
        checkpoint_path, map_location=torch_device, weights_only=False
    )
    tokenizer = BPETokenizer.load(tokenizer_path)
    model_config = model_config_from_dict(checkpoint["config"])
    model_config.vocab_size = tokenizer.vocab_size
    model = GPT(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(torch_device)
    model.eval()

    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    results: List[dict] = []
    for row in rows:
        instruction = row["instruction"]
        reference = row.get("response", "")
        category = row.get("category", "unknown")
        prompt_ids = tokenizer.encode(
            tokenizer.format_chat_prompt(instruction), parse_special=True
        )
        x = torch.tensor([prompt_ids], dtype=torch.long, device=torch_device)
        out = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=None,
            top_p=None,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.end_id,
        )
        prediction = tokenizer.decode(out[0, len(prompt_ids) :].tolist()).strip()
        result = {
            "category": category,
            "instruction": instruction,
            "reference": reference,
            "prediction": prediction,
            "f1": token_f1(prediction, reference),
            "exact": exact_match(prediction, reference),
            "words": len(prediction.split()),
            "repetition": repetition_ratio(prediction),
        }
        results.append(result)

    grouped: Dict[str, List[dict]] = defaultdict(list)
    for result in results:
        grouped[result["category"]].append(result)

    summary: Dict[str, Dict[str, float]] = {}
    for category, items in sorted(grouped.items()):
        summary[category] = {
            "count": len(items),
            "f1": statistics.mean(item["f1"] for item in items),
            "exact": statistics.mean(1.0 if item["exact"] else 0.0 for item in items),
            "words": statistics.mean(item["words"] for item in items),
            "repetition": statistics.mean(item["repetition"] for item in items),
        }
    summary["overall"] = {
        "count": len(results),
        "f1": statistics.mean(item["f1"] for item in results),
        "exact": statistics.mean(1.0 if item["exact"] else 0.0 for item in results),
        "words": statistics.mean(item["words"] for item in results),
        "repetition": statistics.mean(item["repetition"] for item in results),
    }

    payload = {
        "checkpoint": str(checkpoint_path),
        "eval_file": str(eval_path),
        "decoding": {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": repetition_penalty,
        },
        "summary": summary,
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Eval prompts: {len(results)}\n")
    print(f"{'category':20s} {'n':>4s} {'F1':>7s} {'exact':>7s} {'words':>7s} {'rep':>7s}")
    for category, metrics in summary.items():
        print(
            f"{category:20s} {metrics['count']:4.0f} {metrics['f1']:7.3f} "
            f"{metrics['exact']:7.3f} {metrics['words']:7.1f} "
            f"{metrics['repetition']:7.3f}"
        )
    print(f"\nSaved results to {out_path}")

    if show > 0:
        print("\nLowest-scoring prompts:")
        for result in sorted(results, key=lambda item: item["f1"])[:show]:
            print(
                f"\n[{result['category']}] F1={result['f1']:.3f} "
                f"INSTRUCTION: {result['instruction']}\n"
                f"PREDICTION: {result['prediction']}\n"
                f"REFERENCE:  {result['reference']}"
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home() / ".abhiai/checkpoints/sft/ckpt_final.pt",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=default_processed_dir() / "tokenizer.json",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=default_processed_dir() / "technical_eval.jsonl",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--show", type=int, default=8)
    args = parser.parse_args()

    out = args.out or args.checkpoint.parent / "chat_eval.json"
    run_eval(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        eval_path=args.eval_file,
        out_path=out,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        show=args.show,
    )


if __name__ == "__main__":
    main()
