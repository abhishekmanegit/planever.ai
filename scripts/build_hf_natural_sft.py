from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq

from model.paths import data_root, default_processed_dir
from scripts.build_technical_sft import dedupe_by_instruction, read_jsonl, write_jsonl


RAW_DIR = data_root() / "raw_extra" / "hf_natural"
SOURCES = {
    "smol": RAW_DIR / "smol-smoltalk.parquet",
    "dolly": RAW_DIR / "dolly.parquet",
    "oasst": RAW_DIR / "oasst1.parquet",
}
_BAD = re.compile(
    r"https?://|www\.|```|\[[^\]]+\]|<<|as an ai language model|"
    r"references:|bibliography|source:|according to the context|"
    r"postscript|placeholder",
    re.IGNORECASE,
)
_BAD_PROMPT = re.compile(
    r"your response should|you are a|you're a|you are an|you're an|"
    r"pretend|roleplay|act as|exactly \d+|at least \d+|bullet points|"
    r"markdown|word [\"']?[a-z]+[\"']? should appear|wrap(ped)? in",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def clean(text: object) -> str:
    if not isinstance(text, str):
        return ""
    value = " ".join(text.split())
    value = re.sub(r"\s+([,.!?;:])", r"\1", value)
    return value.strip()


def good_pair(instruction: str, response: str) -> bool:
    if not instruction or not response:
        return False
    if len(instruction) < 12 or len(instruction) > 700:
        return False
    if _BAD_PROMPT.search(instruction):
        return False
    if len(response) < 60 or len(response) > 900:
        return False
    words = len(response.split())
    sentences = len([part for part in _SENTENCE.split(response) if part.strip()])
    if words < 18 or words > 130:
        return False
    if sentences < 2 or sentences > 6:
        return False
    if _BAD.search(response):
        return False
    if response.lower().startswith(("i'm sorry", "i am sorry", "as a language model")):
        return False
    return True


def row(instruction: str, response: str, source: str) -> dict:
    return {
        "instruction": clean(instruction),
        "response": clean(response),
        "source": source,
    }


def smol_pairs(limit: int, rng: random.Random) -> List[dict]:
    if not SOURCES["smol"].exists():
        return []
    table = pq.read_table(SOURCES["smol"], columns=["messages", "source"])
    rows: List[dict] = []
    for item in table.to_pylist():
        messages = item.get("messages") or []
        if len(messages) < 2:
            continue
        user = messages[0] if messages[0].get("role") == "user" else None
        assistant = messages[1] if messages[1].get("role") == "assistant" else None
        if user is None or assistant is None:
            continue
        instruction = clean(user.get("content"))
        response = clean(assistant.get("content"))
        if good_pair(instruction, response):
            rows.append(row(instruction, response, "smol-smoltalk"))
    rng.shuffle(rows)
    return rows[:limit]


def dolly_pairs(limit: int, rng: random.Random) -> List[dict]:
    if not SOURCES["dolly"].exists():
        return []
    table = pq.read_table(SOURCES["dolly"])
    rows: List[dict] = []
    for item in table.to_pylist():
        instruction = clean(item.get("instruction"))
        context = clean(item.get("context"))
        response = clean(item.get("response"))
        if context:
            if len(context) > 500:
                continue
            instruction = f"{instruction}\n\nContext: {context}"
        if good_pair(instruction, response):
            rows.append(row(instruction, response, "dolly"))
    rng.shuffle(rows)
    return rows[:limit]


def oasst_pairs(limit: int, rng: random.Random) -> List[dict]:
    if not SOURCES["oasst"].exists():
        return []
    table = pq.read_table(SOURCES["oasst"])
    items = table.to_pylist()
    by_id = {item["message_id"]: item for item in items}
    rows: List[dict] = []
    for item in items:
        if item.get("role") != "assistant" or item.get("lang") != "en":
            continue
        if not item.get("review_result") or item.get("deleted") or item.get("synthetic"):
            continue
        if item.get("rank") not in (0, 1):
            continue
        labels = item.get("labels") or {}
        names = labels.get("name") or []
        values = labels.get("value") or []
        scores = dict(zip(names, values))
        if scores.get("quality", 0.0) < 0.7:
            continue
        if any(scores.get(name, 0.0) > 0.1 for name in ("spam", "pii", "not_appropriate", "hate_speech", "sexual_content", "violence")):
            continue
        parent = by_id.get(item.get("parent_id"))
        if parent is None or parent.get("role") != "prompter":
            continue
        instruction = clean(parent.get("text"))
        response = clean(item.get("text"))
        if good_pair(instruction, response):
            rows.append(row(instruction, response, "oasst1"))
    rng.shuffle(rows)
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a natural-style SFT mix from HF datasets")
    parser.add_argument("--out-dir", type=Path, default=default_processed_dir())
    parser.add_argument("--smol", type=int, default=5000)
    parser.add_argument("--oasst", type=int, default=2000)
    parser.add_argument("--dolly", type=int, default=2000)
    parser.add_argument("--curated", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curated = read_jsonl(out_dir / "natural_train.jsonl")
    rng.shuffle(curated)
    train: List[dict] = curated[: args.curated]
    train.extend(smol_pairs(args.smol, rng))
    train.extend(oasst_pairs(args.oasst, rng))
    train.extend(dolly_pairs(args.dolly, rng))
    train = dedupe_by_instruction(train)
    rng.shuffle(train)

    counts: Dict[str, int] = {}
    for item in train:
        source = item.get("source", "curated")
        counts[source] = counts.get(source, 0) + 1

    write_jsonl(out_dir / "hf_natural_train.jsonl", train)
    print(f"HF natural train: {len(train):,} | " + " | ".join(f"{key}: {value}" for key, value in sorted(counts.items())))
    print(f"Validation stays: {out_dir / 'natural_val.jsonl'}")


if __name__ == "__main__":
    main()
