"""Evaluate generated jokes from a chat checkpoint.

Automatic joke quality is hard, so this script reports proxies: format
compliance, length, repetition, diversity, exact copying, and 4-gram overlap
with the training jokes.  Read the printed samples before deploying.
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
from scripts.evaluate_chat import normalise, repetition_ratio, tokens


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = tokens(text)
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def max_overlap(prediction: str, references: Sequence[set[tuple[str, ...]]], n: int = 4) -> float:
    grams = ngrams(prediction, n)
    if not grams:
        return 1.0
    return max((len(grams & ref) / len(grams) for ref in references), default=0.0)


def joke_format(prediction: str) -> bool:
    text = prediction.strip().lower()
    if len(text.split()) < 6:
        return False
    markers = ("why ", "what ", "how ", "knock knock", "because", "?")
    return any(marker in text for marker in markers)


def load_reference_jokes(path: Path) -> List[str]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = set()
    refs: List[str] = []
    for row in rows:
        text = row["response"].strip()
        key = normalise(text)
        if key and key not in seen:
            seen.add(key)
            refs.append(text)
    return refs


@torch.no_grad()
def run_eval(
    checkpoint_path: Path,
    tokenizer_path: Path,
    eval_path: Path,
    train_path: Path,
    out_path: Path,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    show: int,
) -> Dict[str, object]:
    torch_device = torch.device(resolve_device(device))
    checkpoint = torch.load(checkpoint_path, map_location=torch_device, weights_only=False)
    tokenizer = BPETokenizer.load(tokenizer_path)
    model_config = model_config_from_dict(checkpoint["config"])
    model_config.vocab_size = tokenizer.vocab_size
    model = GPT(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(torch_device)
    model.eval()

    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    references = load_reference_jokes(train_path)
    ref_ngrams = [ngrams(text, 4) for text in references]
    ref_normalised = {normalise(text) for text in references}

    results: List[dict] = []
    for row in rows:
        instruction = row["instruction"]
        category = row.get("category", "humor")
        prompt_ids = tokenizer.encode(
            tokenizer.format_chat_prompt(instruction), parse_special=True
        )
        x = torch.tensor([prompt_ids], dtype=torch.long, device=torch_device)
        out = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.end_id,
        )
        prediction = tokenizer.decode(out[0, len(prompt_ids) :].tolist()).strip()
        prediction_tokens = tokens(prediction)
        results.append(
            {
                "category": category,
                "instruction": instruction,
                "prediction": prediction,
                "words": len(prediction_tokens),
                "repetition": repetition_ratio(prediction),
                "format": joke_format(prediction),
                "copy": normalise(prediction) in ref_normalised,
                "max_overlap": max_overlap(prediction, ref_ngrams),
            }
        )

    grouped: Dict[str, List[dict]] = defaultdict(list)
    for result in results:
        grouped[result["category"]].append(result)
    grouped["overall"] = results

    def distinct_ratio(predictions: Sequence[str], n: int) -> float:
        all_grams: List[tuple[str, ...]] = []
        for prediction in predictions:
            words = tokens(prediction)
            all_grams.extend(tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1)))
        if not all_grams:
            return 0.0
        return len(set(all_grams)) / len(all_grams)

    summary: Dict[str, Dict[str, float]] = {}
    for category, items in sorted(grouped.items()):
        predictions = [item["prediction"] for item in items]
        summary[category] = {
            "count": len(items),
            "words": statistics.mean(item["words"] for item in items),
            "repetition": statistics.mean(item["repetition"] for item in items),
            "format_rate": statistics.mean(1.0 if item["format"] else 0.0 for item in items),
            "copy_rate": statistics.mean(1.0 if item["copy"] else 0.0 for item in items),
            "max_overlap": statistics.mean(item["max_overlap"] for item in items),
            "distinct_1": distinct_ratio(predictions, 1),
            "distinct_2": distinct_ratio(predictions, 2),
        }

    payload = {
        "checkpoint": str(checkpoint_path),
        "eval_file": str(eval_path),
        "decoding": {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": repetition_penalty,
        },
        "summary": summary,
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Prompts: {len(results)}\n")
    print(
        f"{'category':16s} {'n':>3s} {'words':>6s} {'rep':>6s} "
        f"{'format':>7s} {'copy':>6s} {'overlap':>8s} {'d1':>6s} {'d2':>6s}"
    )
    for category, metrics in summary.items():
        print(
            f"{category:16s} {metrics['count']:3.0f} {metrics['words']:6.1f} "
            f"{metrics['repetition']:6.3f} {metrics['format_rate']:7.2f} "
            f"{metrics['copy_rate']:6.2f} {metrics['max_overlap']:8.2f} "
            f"{metrics['distinct_1']:6.2f} {metrics['distinct_2']:6.2f}"
        )
    print(f"\nSaved results to {out_path}")

    if show > 0:
        print("\nSample generations:")
        for result in results[:show]:
            print(
                f"\n[{result['category']}] {result['instruction']}\n"
                f"-> {result['prediction']}\n"
                f"words={result['words']} rep={result['repetition']:.2f} "
                f"copy={result['copy']} overlap={result['max_overlap']:.2f}"
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home() / ".abhiai/checkpoints/sft/ckpt_final.pt",
    )
    parser.add_argument("--tokenizer", type=Path, default=default_processed_dir() / "tokenizer.json")
    parser.add_argument("--eval-file", type=Path, default=default_processed_dir() / "humor_eval.jsonl")
    parser.add_argument(
        "--train-file",
        type=Path,
        default=default_processed_dir() / "humor_train.jsonl",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--show", type=int, default=10)
    args = parser.parse_args()

    out = args.out or args.checkpoint.parent / "humor_eval.json"
    run_eval(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        eval_path=args.eval_file,
        train_path=args.train_file,
        out_path=out,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        show=args.show,
    )


if __name__ == "__main__":
    main()
