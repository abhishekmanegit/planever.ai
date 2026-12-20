from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.paths import default_processed_dir
from scripts.build_hf_natural_sft import dolly_pairs, oasst_pairs, smol_pairs
from scripts.build_technical_sft import dedupe_by_instruction, read_jsonl, write_jsonl

NATIVE_TRAIN = {
    "technical_replay": "sft_technical_train.jsonl",
    "smalltalk_replay": "smalltalk_train.jsonl",
    "curated_natural": "natural_train.jsonl",
}
NATIVE_VAL = [
    "natural_val.jsonl",
    "sft_technical_val.jsonl",
    "smalltalk_val.jsonl",
]


def sample_native(name: str, file_name: str, limit: int, rng: random.Random, out_dir: Path) -> List[dict]:
    rows = read_jsonl(out_dir / file_name)
    rng.shuffle(rows)
    return [
        {
            "instruction": item["instruction"],
            "response": item["response"],
            "source": name,
        }
        for item in rows[:limit]
        if item.get("instruction") and item.get("response")
    ]


def build_val(out_dir: Path) -> List[dict]:
    rows: List[dict] = []
    for file_name in NATIVE_VAL:
        for item in read_jsonl(out_dir / file_name):
            if item.get("instruction") and item.get("response"):
                rows.append(
                    {
                        "instruction": item["instruction"],
                        "response": item["response"],
                        "source": "validation",
                    }
                )
    return dedupe_by_instruction(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build replay-heavy HF SFT mix")
    parser.add_argument("--out-dir", type=Path, default=default_processed_dir())
    parser.add_argument("--hf-smol", type=int, default=1000)
    parser.add_argument("--hf-oasst", type=int, default=2500)
    parser.add_argument("--hf-dolly", type=int, default=1500)
    parser.add_argument("--technical-replay", type=int, default=2000)
    parser.add_argument("--smalltalk-replay", type=int, default=1500)
    parser.add_argument("--curated-natural", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train: List[dict] = []
    train.extend(sample_native("technical_replay", NATIVE_TRAIN["technical_replay"], args.technical_replay, rng, out_dir))
    train.extend(sample_native("smalltalk_replay", NATIVE_TRAIN["smalltalk_replay"], args.smalltalk_replay, rng, out_dir))
    train.extend(sample_native("curated_natural", NATIVE_TRAIN["curated_natural"], args.curated_natural, rng, out_dir))
    train.extend(smol_pairs(args.hf_smol, rng))
    train.extend(oasst_pairs(args.hf_oasst, rng))
    train.extend(dolly_pairs(args.hf_dolly, rng))
    train = dedupe_by_instruction(train)
    rng.shuffle(train)

    val = build_val(out_dir)
    write_jsonl(out_dir / "hf_replay_train.jsonl", train)
    write_jsonl(out_dir / "hf_replay_val.jsonl", val)

    counts: Dict[str, int] = Counter(item.get("source", "unknown") for item in train)
    print(f"HF replay train: {len(train):,} | " + " | ".join(f"{key}: {value}" for key, value in sorted(counts.items())))
    print(f"HF replay validation: {len(val):,}")


if __name__ == "__main__":
    main()
