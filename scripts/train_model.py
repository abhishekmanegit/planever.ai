"""End-to-end pretraining orchestration: tokenizer -> data -> model.

Usage:
    python scripts/train_model.py --max-steps 100
    python scripts/train_model.py --retrain-tokenizer --prepare-data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import load_config
from model.tokenizer import BPETokenizer
from scripts.train_tokenizer import train_tokenizer
from training.prepare_data import prepare_data
from training.pretrain import train as pretrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare data and pretrain AbhiAI")
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument(
        "--extra-raw-dir",
        action="append",
        default=None,
        help="Additional raw text directory (repeatable).",
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--retrain-tokenizer", action="store_true")
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-from",
        default=None,
        help="Continue from these weights with a fresh optimizer/schedule.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_dir = Path(args.data_dir or config.data.processed_dir)
    tokenizer_path = Path(args.tokenizer or data_dir / "tokenizer.json")

    if args.retrain_tokenizer or not tokenizer_path.exists():
        train_tokenizer(
            config_path=args.config,
            raw_dir=args.raw_dir,
            out_path=str(tokenizer_path),
        )

    if args.prepare_data or not (data_dir / "train.bin").exists():
        tokenizer = BPETokenizer.load(tokenizer_path)
        prepare_data(
            raw_dir=args.raw_dir,
            processed_dir=data_dir,
            tokenizer=tokenizer,
            train_split=config.data.train_split,
            seed=config.data.seed,
            min_chars=config.data.min_paragraph_chars,
            max_chars=config.data.max_paragraph_chars,
            add_eos=config.data.add_eos_between_documents,
            extra_raw_dirs=args.extra_raw_dir,
        )

    pretrain(
        config_path=args.config,
        tokenizer_path=str(tokenizer_path),
        data_dir=str(data_dir),
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        device=args.device,
        resume=args.resume,
        init_from=args.init_from,
    )


if __name__ == "__main__":
    main()
