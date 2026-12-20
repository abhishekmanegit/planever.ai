"""Build a larger, CPU-friendly pretraining corpus from WikiText-103.

WikiText-103 is derived from Wikipedia (CC BY-SA).  It ships as Parquet
files where every row is a paragraph.  Reconstructing articles from
WikiText headings is fragile (math lines can look like headings), so this
script filters at the paragraph level instead:

1. stream the Parquet files row group by row group (low memory),
2. clean the pre-tokenized WikiText spacing (`` @-@ `` and similar),
3. keep paragraphs that mention at least one core technical term and enough
   technical keywords overall,
4. group the surviving paragraphs into a small number of ``.txt`` documents,
5. write attribution next to the corpus.

The output directory is passed to ``prepare_data`` as an extra raw directory,
so the original ``data/raw`` corpus stays untouched.

Usage:
    python scripts/build_wikitext_corpus.py \
        --parquet ~/.abhiai/data/raw_wikitext/train-00000.parquet \
        --parquet ~/.abhiai/data/raw_wikitext/train-00001.parquet \
        --out-dir ~/.abhiai/data/raw_extra/wikitext_tech \
        --max-chars 20000000
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Iterable, List, Sequence

import pyarrow.parquet as pq


STRONG_KEYWORDS: List[str] = [
    "algorithm", "computer", "software", "programming", "database",
    "compiler", "operating system", "machine learning",
    "artificial intelligence", "neural network", "data structure",
    "source code", "object-oriented", "polymorphism", "inheritance",
    "binary search", "hash table", "linked list", "binary tree",
    "time complexity", "computer science", "computer program",
    "programming language", "software engineering", "computer network",
    "computer architecture", "central processing unit", "file system",
    "virtual memory", "internet protocol", "domain name system",
    "relational database", "database index", "database normalization",
    "sql", "http", "tcp", "ip address", "encryption", "cryptography",
    "mathematics", "theorem", "probability", "statistics", "linear algebra",
    "calculus", "matrix", "geometry", "physics", "engineering", "robotics",
    "electronics", "circuit", "semiconductor", "telecommunication", "java",
    "python", "javascript", "c++", "linux", "kernel", "bytecode",
    "recursion", "sorting algorithm", "search algorithm", "graph theory",
    "boolean algebra", "set theory", "number theory", "combinatorics",
    "computational complexity", "api", "json", "html", "css", "react",
    "node.js", "design pattern", "unit testing", "version control", "git",
    "devops", "agile software", "scrum", "kanban", "software testing",
    "requirements engineering", "software architecture", "code review",
    "continuous integration", "web development", "client-server",
    "packet switching", "ethernet", "wi-fi", "router", "network topology",
    "osi model", "transmission control protocol", "domain name",
    "internet protocol suite", "computer security", "hash function",
    "public-key cryptography", "firewall", "transport layer security",
    "deep learning", "natural language processing", "transformer",
    "backpropagation", "gradient descent", "cross-entropy", "softmax",
    "regularization", "overfitting", "large language model", "cpu", "gpu",
    "binary number", "discrete mathematics", "turing",
]

CORE_KEYWORDS: List[str] = [
    "algorithm", "computer", "software", "programming", "database",
    "compiler", "operating system", "machine learning",
    "artificial intelligence", "data structure", "programming language",
    "computer science", "computer network", "computer architecture",
    "encryption", "java", "python", "javascript", "c++", "linux", "kernel",
    "recursion", "sorting algorithm", "search algorithm", "api", "json",
    "html", "css", "react", "node.js", "design pattern", "software testing",
    "version control", "git", "devops", "web development", "packet switching",
    "ethernet", "router", "network topology", "internet protocol",
    "domain name system", "computer security", "hash function",
    "cryptography", "deep learning", "natural language processing",
    "transformer", "backpropagation", "gradient descent",
    "large language model", "cpu", "gpu", "turing",
]

SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?)\]])")
SPACE_AFTER_OPEN = re.compile(r"([(\[])\s+")
MULTI_SPACE = re.compile(r"\s{2,}")
HEADING = re.compile(r"^\s*=+.*=+\s*$")


def _build_keyword_pattern(keywords: Sequence[str]) -> re.Pattern:
    """One alternation that matches whole terms only.

    Whole-term matching means ``api`` does not match inside ``capital``.
    Longer alternatives come first so ``javascript`` wins over ``java``.
    """
    alternatives = "|".join(
        re.escape(keyword) for keyword in sorted(keywords, key=len, reverse=True)
    )
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)


STRONG_PATTERN = _build_keyword_pattern(STRONG_KEYWORDS)
CORE_PATTERN = _build_keyword_pattern(CORE_KEYWORDS)


def clean_wikitext_line(text: str) -> str:
    """Undo WikiText's pre-tokenization artifacts and drop heading lines."""
    text = text.strip()
    if not text or HEADING.match(text):
        return ""
    text = (
        text.replace(" @-@ ", "-")
        .replace(" @,@ ", ", ")
        .replace(" @.@ ", ". ")
        .replace(" @#@ ", " #")
    )
    text = SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = SPACE_AFTER_OPEN.sub(r"\1", text)
    text = MULTI_SPACE.sub(" ", text)
    return text.strip()


def iter_paragraphs(
    parquet_paths: Sequence[Path],
    min_chars: int,
) -> Iterable[str]:
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for row_group in range(parquet_file.metadata.num_row_groups):
            batch = parquet_file.read_row_group(row_group, columns=["text"])
            for raw_line in batch.column("text").to_pylist():
                if not raw_line:
                    continue
                cleaned = clean_wikitext_line(raw_line)
                if len(cleaned) >= min_chars:
                    yield cleaned


def paragraph_score(text: str) -> tuple[int, int, bool]:
    matches = [match.group(0).lower() for match in STRONG_PATTERN.finditer(text)]
    distinct = len(set(matches))
    hits = len(matches)
    has_core = CORE_PATTERN.search(text) is not None
    return distinct, hits, has_core


def build_corpus(
    parquet_paths: Sequence[Path],
    out_dir: Path,
    max_chars: int,
    min_chars: int,
    min_distinct: int,
    min_hits: int,
    paragraphs_per_file: int,
    progress_every: int,
    overwrite: bool,
    stride: int = 1,
    require_technical: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*.txt"))
    if existing and not overwrite:
        raise FileExistsError(
            f"{out_dir} already contains {len(existing)} .txt files; "
            "pass --overwrite to rebuild it."
        )
    if overwrite:
        for path in existing:
            path.unlink()

    started = time.time()
    scanned = 0
    matched = 0
    written_chars = 0
    written_files = 0
    buffer: List[str] = []
    buffer_chars = 0
    reached_budget = False
    prefix = "wikitext_tech" if require_technical else "wikitext_general"

    def flush_buffer() -> None:
        nonlocal buffer, buffer_chars, written_files, written_chars
        if not buffer:
            return
        path = out_dir / f"{prefix}_{written_files:05d}.txt"
        path.write_text("\n\n".join(buffer), encoding="utf-8")
        written_files += 1
        written_chars += buffer_chars
        buffer = []
        buffer_chars = 0

    for paragraph in iter_paragraphs(parquet_paths, min_chars):
        scanned += 1
        if progress_every > 0 and scanned % progress_every == 0:
            elapsed = time.time() - started
            print(
                f"  scanned {scanned:,} paragraphs | kept {matched:,} "
                f"| {written_chars / 1e6:.1f}M chars | {elapsed / 60:.1f} min",
                flush=True,
            )
        if reached_budget:
            break

        if stride > 1 and scanned % stride != 0:
            continue

        if require_technical:
            distinct, hits, has_core = paragraph_score(paragraph)
            if not has_core or distinct < min_distinct or hits < min_hits:
                continue

        matched += 1
        buffer.append(paragraph)
        buffer_chars += len(paragraph)
        if len(buffer) >= paragraphs_per_file:
            flush_buffer()
        if written_chars + buffer_chars >= max_chars:
            reached_budget = True

    flush_buffer()

    (out_dir / "attribution.json").write_text(
        json.dumps(
            {
                "source_dataset": "WikiText-103 (Salesforce/wikitext)",
                "source_files": [str(path) for path in parquet_paths],
                "license": "CC BY-SA 4.0",
                "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "written_files": written_files,
                "written_chars": written_chars,
                "matched_paragraphs": matched,
                "require_technical": require_technical,
                "stride": stride,
                "max_chars": max_chars,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "ATTRIBUTION.md").write_text(
        "\n".join(
            [
                "# WikiText-103 corpus attribution",
                "",
                "The text files in this directory come from **WikiText-103**,",
                "which is derived from Wikipedia and licensed under",
                "**CC BY-SA 4.0**",
                "(https://creativecommons.org/licenses/by-sa/4.0/).",
                "They are used as educational training data. Keep this",
                "attribution and the share-alike terms if you redistribute the",
                "corpus or a trained model.",
                "",
                f"- Source: https://huggingface.co/datasets/Salesforce/wikitext",
                f"- Paragraphs kept: {matched:,}",
                f"- Characters kept: {written_chars:,}",
                f"- Files written: {written_files:,}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    summary = {
        "out_dir": str(out_dir),
        "scanned_paragraphs": scanned,
        "matched_paragraphs": matched,
        "written_files": written_files,
        "written_chars": written_chars,
        "max_chars": max_chars,
        "min_chars": min_chars,
        "min_distinct": min_distinct,
        "min_hits": min_hits,
        "stride": stride,
        "require_technical": require_technical,
        "elapsed_sec": round(time.time() - started, 2),
    }
    print(
        f"Done: {matched:,} paragraphs / {written_chars:,} chars in "
        f"{summary['elapsed_sec'] / 60:.1f} min -> {out_dir}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a technical WikiText-103 pretraining corpus"
    )
    parser.add_argument(
        "--parquet",
        action="append",
        default=None,
        help="Parquet file to read; repeat for multiple files.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path.home() / ".abhiai/data/raw_extra/wikitext_tech"),
    )
    parser.add_argument("--max-chars", type=int, default=20_000_000)
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--min-distinct", type=int, default=1)
    parser.add_argument("--min-hits", type=int, default=2)
    parser.add_argument("--paragraphs-per-file", type=int, default=100)
    parser.add_argument("--progress-every", type=int, default=20_000)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Keep every Nth paragraph; use >1 for a spread-out general corpus.",
    )
    parser.add_argument(
        "--general",
        action="store_true",
        help="Skip the technical keyword filter and sample general WikiText.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    parquet_paths = args.parquet or [
        str(Path.home() / ".abhiai/data/raw_wikitext/train-00000.parquet"),
        str(Path.home() / ".abhiai/data/raw_wikitext/train-00001.parquet"),
    ]
    paths = [Path(path) for path in parquet_paths]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Parquet file not found: {path}")

    build_corpus(
        parquet_paths=paths,
        out_dir=Path(args.out_dir),
        max_chars=args.max_chars,
        min_chars=args.min_chars,
        min_distinct=args.min_distinct,
        min_hits=args.min_hits,
        paragraphs_per_file=args.paragraphs_per_file,
        progress_every=args.progress_every,
        overwrite=args.overwrite,
        stride=max(1, args.stride),
        require_technical=not args.general,
    )


if __name__ == "__main__":
    main()
