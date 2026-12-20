"""Train our byte-level BPE tokenizer on the collected corpus.

Usage:
    python scripts/train_tokenizer.py --config configs/model_config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import load_config
from model.paths import default_tokenizer_path
from model.tokenizer import BPETokenizer
from training.prepare_data import (
    iter_document_paths,
    normalize_text,
    read_document,
)


def train_tokenizer(
    config_path: str = "configs/model_config.yaml",
    raw_dir: str = "data/raw",
    out_path: str | None = None,
    vocab_size: int | None = None,
    min_frequency: int | None = None,
    max_chars: int | None = None,
    verbose: bool = True,
) -> BPETokenizer:
    config = load_config(config_path)
    out_path = str(out_path or default_tokenizer_path())
    vocab_size = vocab_size or config.tokenizer.vocab_size
    min_frequency = (
        config.tokenizer.min_frequency if min_frequency is None else min_frequency
    )

    document_paths = iter_document_paths(raw_dir)
    if not document_paths:
        raise RuntimeError(f"No documents found under {raw_dir}")

    # First pass: count characters so we can report progress. Text is read one
    # document at a time; the full corpus is never held in memory.
    total_chars = 0
    for path in document_paths:
        text = normalize_text(read_document(path))
        total_chars += len(text)
        if max_chars is not None and total_chars >= max_chars:
            total_chars = max_chars
            break

    def iter_texts():
        used = 0
        for path in document_paths:
            text = normalize_text(read_document(path))
            if max_chars is not None and used + len(text) > max_chars:
                remaining = max_chars - used
                if remaining > 0:
                    yield text[:remaining]
                break
            yield text
            used += len(text)

    if verbose:
        print(
            f"Training BPE on {len(document_paths)} documents / "
            f"{total_chars:,} characters (target vocab={vocab_size})"
        )
    tokenizer = BPETokenizer(special_tokens=config.tokenizer.special_tokens)
    tokenizer.train(
        iter_texts(),
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        verbose=verbose,
    )
    tokenizer.save(out_path)

    if verbose:
        sample_parts = []
        sample_chars = 0
        for path in document_paths:
            text = normalize_text(read_document(path))
            sample_parts.append(text[: 200_000 - sample_chars])
            sample_chars += len(sample_parts[-1])
            if sample_chars >= 200_000:
                break
        sample = "\n".join(sample_parts)[:200_000]
        token_count = len(tokenizer.encode(sample, parse_special=True))
        ratio = len(sample) / max(1, token_count)
        print(
            f"Saved tokenizer: {out_path}\n"
            f"Vocabulary: {tokenizer.vocab_size:,} | merges: {len(tokenizer.merges):,}\n"
            f"Compression on sample: {ratio:.2f} characters/token"
        )
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AbhiAI BPE tokenizer")
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out", default=None)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--min-frequency", type=int, default=None)
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    train_tokenizer(
        config_path=args.config,
        raw_dir=args.raw_dir,
        out_path=args.out,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_chars=args.max_chars,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
