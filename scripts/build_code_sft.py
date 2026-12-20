from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq

from model.paths import default_processed_dir
from scripts.build_hf_expansion_sft import _BAD_CODE, SOURCES, clean_code, good_code_pair
from scripts.build_hf_replay_sft import build_val, sample_native
from scripts.build_technical_sft import CODE_EVAL, dedupe_by_instruction, write_jsonl

_FENCE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\n(.*?)```", re.DOTALL)


def extract_code(text: object) -> str:
    value = clean_code(text)
    match = _FENCE.search(value)
    if match:
        return clean_code(match.group(1))
    return value


def good_short_code_pair(instruction: str, response: str) -> bool:
    if not good_code_pair(instruction, response):
        return False
    if len(instruction) > 300 or len(response) > 600:
        return False
    if "\n" not in response:
        return False
    if not re.search(r"\b(def|for|while|return|import|class|print)\b", response):
        return False
    if _BAD_CODE.search(response):
        return False
    return True


def magicoder_pairs(limit: int, rng: random.Random) -> List[dict]:
    path = SOURCES["magicoder"]
    if not path.exists():
        return []
    table = pq.read_table(path, columns=["lang", "problem", "solution"])
    rows: List[dict] = []
    for item in table.to_pylist():
        if item.get("lang") != "python":
            continue
        instruction = clean_code(item.get("problem"))
        response = extract_code(item.get("solution"))
        if good_short_code_pair(instruction, response):
            rows.append({"instruction": instruction, "response": response, "source": "magicoder_code"})
    rng.shuffle(rows)
    return rows[:limit]


def glaive_pairs(limit: int, rng: random.Random) -> List[dict]:
    path = SOURCES["glaive"]
    if not path.exists():
        return []
    table = pq.read_table(path, columns=["question", "answer"])
    rows: List[dict] = []
    for item in table.to_pylist():
        instruction = clean_code(item.get("question"))
        if "python" not in instruction.lower():
            continue
        response = extract_code(item.get("answer"))
        if good_short_code_pair(instruction, response):
            rows.append({"instruction": instruction, "response": response, "source": "glaive_code"})
    rng.shuffle(rows)
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a short-answer code-focused SFT mix")
    parser.add_argument("--out-dir", type=Path, default=default_processed_dir())
    parser.add_argument("--magicoder", type=int, default=2000)
    parser.add_argument("--glaive", type=int, default=1000)
    parser.add_argument("--curated-repeat", type=int, default=4)
    parser.add_argument("--technical-replay", type=int, default=400)
    parser.add_argument("--smalltalk-replay", type=int, default=200)
    parser.add_argument("--curated-natural", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train: List[dict] = []
    for instruction, response in CODE_EVAL:
        for _ in range(args.curated_repeat):
            train.append({"instruction": instruction, "response": response, "source": "curated_code"})
    train.extend(magicoder_pairs(args.magicoder, rng))
    train.extend(glaive_pairs(args.glaive, rng))
    train.extend(sample_native("technical_replay", "sft_technical_train.jsonl", args.technical_replay, rng, out_dir))
    train.extend(sample_native("smalltalk_replay", "smalltalk_train.jsonl", args.smalltalk_replay, rng, out_dir))
    train.extend(sample_native("curated_natural", "natural_train.jsonl", args.curated_natural, rng, out_dir))
    train = dedupe_by_instruction(train)
    rng.shuffle(train)

    val = build_val(out_dir)
    write_jsonl(out_dir / "code_sft_train.jsonl", train)
    write_jsonl(out_dir / "code_sft_val.jsonl", val)

    counts: Dict[str, int] = Counter(item.get("source", "unknown") for item in train)
    print(f"Code SFT train: {len(train):,} | " + " | ".join(f"{key}: {value}" for key, value in sorted(counts.items())))
    print(f"Code SFT validation: {len(val):,}")


if __name__ == "__main__":
    main()
