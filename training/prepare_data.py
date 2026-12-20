"""Dataset collection, cleaning, deduplication, splitting and tokenization.

Pipeline
--------
1. Read every ``.txt`` / ``.md`` file under ``data/raw``.
2. Normalise Unicode and whitespace.
3. Split documents into paragraphs and remove exact duplicates.
4. Split *documents* (not paragraphs) into train/validation to avoid leakage.
5. Encode with our own BPE tokenizer and append an EOS token per document.
6. Write ``train.bin`` / ``val.bin`` as uint16 arrays plus readable text and
   a metadata JSON file.

The ``.bin`` files are what the training loop memory-maps; they contain only
token ids, which is far more compact than re-tokenizing text every step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from model.config import load_config
from model.tokenizer import BPETokenizer


def iter_document_paths(
    raw_dir: str | Path,
    extra_raw_dirs: Sequence[str | Path] | None = None,
) -> List[Path]:
    """Return document paths only; text is read lazily, one file at a time.

    ``extra_raw_dirs`` lets large corpora live outside the repository (for
    example under ``~/.abhiai``) without copying them onto a slow mount.
    """
    roots = [Path(raw_dir)]
    roots.extend(Path(path) for path in (extra_raw_dirs or []))
    paths: List[Path] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Raw data directory not found: {root}")
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in {".txt", ".md"}:
                continue
            if path.name.lower() in {"attribution.md", "readme.md"}:
                continue
            paths.append(path)
    return paths


def read_document(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\t", "    ")
    text = "".join(
        ch for ch in text if ch == "\n" or ch == " " or unicodedata.category(ch)[0] != "C"
    )
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def split_paragraphs(
    text: str,
    min_chars: int = 80,
    max_chars: int = 4000,
) -> List[str]:
    raw_parts = [part.strip() for part in text.split("\n\n")]
    paragraphs: List[str] = []
    for part in raw_parts:
        if len(part) < min_chars:
            continue
        if len(part) <= max_chars:
            paragraphs.append(part)
            continue
        # Split very long paragraphs into sentence-ish chunks.
        sentences = part.replace("\n", " ").split(". ")
        chunk = ""
        for sentence in sentences:
            candidate = sentence if not chunk else chunk + ". " + sentence
            if len(candidate) > max_chars and chunk:
                paragraphs.append(chunk.strip())
                chunk = sentence
            else:
                chunk = candidate
        if len(chunk.strip()) >= min_chars:
            paragraphs.append(chunk.strip())
    return paragraphs


def _fingerprint(text: str) -> str:
    normalised = " ".join(text.lower().split())
    return hashlib.sha1(normalised.encode("utf-8")).hexdigest()


def deduplicate_paragraphs(paragraphs: List[str]) -> List[str]:
    seen = set()
    unique = []
    for paragraph in paragraphs:
        fingerprint = _fingerprint(paragraph)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(paragraph)
    return unique


def split_document_paths(
    paths: List[Path],
    train_split: float,
    seed: int,
) -> Tuple[List[Path], List[Path]]:
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    n_train = max(1, int(len(shuffled) * train_split))
    if n_train >= len(shuffled) and len(shuffled) > 1:
        n_train = len(shuffled) - 1
    return shuffled[:n_train], shuffled[n_train:] or shuffled[:1]


def _tokenize_split_to_files(
    document_paths: List[Path],
    tokenizer: BPETokenizer,
    bin_path: Path,
    txt_path: Path,
    dtype: np.dtype,
    min_chars: int,
    max_chars: int,
    add_eos: bool,
) -> Dict[str, int]:
    """Stream documents to disk instead of holding all token ids in RAM."""
    stats = {
        "documents": 0,
        "paragraphs": 0,
        "tokens": 0,
        "characters": 0,
    }
    seen_global = set()
    first_document = True

    with bin_path.open("wb") as bin_file, txt_path.open("w", encoding="utf-8") as txt_file:
        for path in document_paths:
            try:
                raw_text = read_document(path)
            except OSError as exc:
                print(f"Skipping {path}: {exc}")
                continue
            cleaned = normalize_text(raw_text)
            paragraphs = split_paragraphs(cleaned, min_chars, max_chars)
            paragraphs = deduplicate_paragraphs(paragraphs)
            paragraphs = [p for p in paragraphs if _fingerprint(p) not in seen_global]
            for paragraph in paragraphs:
                seen_global.add(_fingerprint(paragraph))
            if not paragraphs:
                continue

            body = "\n\n".join(paragraphs)
            ids = tokenizer.encode(body, parse_special=True)
            if add_eos:
                ids.append(tokenizer.eos_id)

            np.asarray(ids, dtype=dtype).tofile(bin_file)
            if not first_document:
                txt_file.write("\n\n<eos>\n\n")
            txt_file.write(body)
            first_document = False

            stats["documents"] += 1
            stats["paragraphs"] += len(paragraphs)
            stats["tokens"] += len(ids)
            stats["characters"] += len(body)

    return stats


def prepare_data(
    raw_dir: str | Path,
    processed_dir: str | Path,
    tokenizer: BPETokenizer,
    train_split: float = 0.9,
    seed: int = 42,
    min_chars: int = 80,
    max_chars: int = 4000,
    add_eos: bool = True,
    verbose: bool = True,
    extra_raw_dirs: Sequence[str | Path] | None = None,
) -> dict:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    document_paths = iter_document_paths(raw_dir, extra_raw_dirs)
    if not document_paths:
        raise RuntimeError(f"No .txt/.md documents found under {raw_dir}")

    train_paths, val_paths = split_document_paths(document_paths, train_split, seed)

    dtype = np.uint32 if tokenizer.vocab_size > 65535 else np.uint16
    if verbose:
        print(f"Found {len(document_paths)} documents; tokenizing in streaming mode...")

    train_stats = _tokenize_split_to_files(
        train_paths,
        tokenizer,
        processed_dir / "train.bin",
        processed_dir / "train.txt",
        dtype,
        min_chars,
        max_chars,
        add_eos,
    )
    val_stats = _tokenize_split_to_files(
        val_paths,
        tokenizer,
        processed_dir / "val.bin",
        processed_dir / "val.txt",
        dtype,
        min_chars,
        max_chars,
        add_eos,
    )

    metadata = {
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "train_split": train_split,
        "seed": seed,
        "dtype": np.dtype(dtype).name,
        "add_eos_between_documents": add_eos,
        "extra_raw_dirs": [str(path) for path in (extra_raw_dirs or [])],
        "train": train_stats,
        "validation": val_stats,
        "train_documents": [str(path) for path in train_paths],
        "validation_documents": [str(path) for path in val_paths],
        "total_tokens": train_stats["tokens"] + val_stats["tokens"],
    }
    (processed_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if verbose:
        print(
            f"Train: {train_stats['tokens']:,} tokens / "
            f"{train_stats['documents']} docs\n"
            f"Val:   {val_stats['tokens']:,} tokens / "
            f"{val_stats['documents']} docs\n"
            f"Saved to {processed_dir}"
        )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AbhiAI pretraining data")
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument(
        "--extra-raw-dir",
        action="append",
        default=None,
        help="Additional raw text directory (repeatable).",
    )
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-chars", type=int, default=4000)
    args = parser.parse_args()

    config = load_config(args.config)
    processed_dir = Path(args.processed_dir or config.data.processed_dir)
    tokenizer_path = Path(args.tokenizer or processed_dir / "tokenizer.json")

    tokenizer = BPETokenizer.load(tokenizer_path)
    prepare_data(
        raw_dir=args.raw_dir,
        processed_dir=processed_dir,
        tokenizer=tokenizer,
        train_split=args.train_split,
        seed=args.seed,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        extra_raw_dirs=args.extra_raw_dir,
    )


if __name__ == "__main__":
    main()
