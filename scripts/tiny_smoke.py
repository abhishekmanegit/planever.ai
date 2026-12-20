"""End-to-end smoke test on a tiny synthetic dataset.

This is the verification step requested before any long training run:
tokenizer -> preprocessing -> short pretraining -> checkpoint -> generation.

Run:
    python scripts/tiny_smoke.py --steps 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import load_config
from model.tokenizer import BPETokenizer
from scripts.make_tiny_corpus import generate_text
from scripts.train_tokenizer import train_tokenizer
from training.evaluate import evaluate_checkpoint
from training.prepare_data import prepare_data
from training.pretrain import train as pretrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the tiny AbhiAI smoke test")
    parser.add_argument("--config", default="configs/tiny_config.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--raw-dir", default="tests/fixtures/tiny_raw")
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = raw_dir / "tiny_corpus.txt"
    if not corpus_path.exists():
        corpus_path.write_text(generate_text(), encoding="utf-8")
        print(f"Generated tiny corpus: {corpus_path}")

    processed_dir = Path(config.data.processed_dir)
    tokenizer_path = processed_dir / "tokenizer.json"
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("1. Training tiny tokenizer")
    train_tokenizer(
        config_path=args.config,
        raw_dir=str(raw_dir),
        out_path=str(tokenizer_path),
        vocab_size=config.tokenizer.vocab_size,
        min_frequency=config.tokenizer.min_frequency,
        verbose=True,
    )

    print("=" * 70)
    print("2. Preparing tiny dataset")
    tokenizer = BPETokenizer.load(tokenizer_path)
    metadata = prepare_data(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        tokenizer=tokenizer,
        train_split=config.data.train_split,
        seed=config.data.seed,
        min_chars=config.data.min_paragraph_chars,
        max_chars=config.data.max_paragraph_chars,
        add_eos=config.data.add_eos_between_documents,
    )
    print(metadata)

    print("=" * 70)
    print("3. Short pretraining run")
    checkpoint = pretrain(
        config_path=args.config,
        tokenizer_path=str(tokenizer_path),
        data_dir=str(processed_dir),
        max_steps=args.steps,
        device="cpu",
    )

    print("=" * 70)
    print("4. Evaluation and generation")
    result = evaluate_checkpoint(
        checkpoint_path=str(checkpoint),
        tokenizer_path=str(tokenizer_path),
        val_bin=str(processed_dir / "val.bin"),
        eval_steps=1,
        device="cpu",
        prompts=["Arrays and linked lists are", "A database index is"],
    )
    print("=" * 70)
    print(
        f"Smoke test complete. Parameters={result['parameters']:,}, "
        f"val_loss={result['loss']:.4f}, ppl={result['perplexity']:.2f}"
    )
    print(f"Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
