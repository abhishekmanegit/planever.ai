from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq

from model.paths import data_root, default_processed_dir
from scripts.build_hf_natural_sft import _BAD_PROMPT, clean, dolly_pairs, good_pair, oasst_pairs, row, smol_pairs
from scripts.build_hf_replay_sft import build_val, sample_native
from scripts.build_technical_sft import dedupe_by_instruction, write_jsonl

RAW_DIR = data_root() / "raw_extra" / "hf_natural"
SOURCES = {
    "ultrachat": RAW_DIR / "ultrachat_train_sft_0.parquet",
    "magicoder": RAW_DIR / "magicoder_oss_instruct.parquet",
    "glaive": RAW_DIR / "glaive_code_assistant.parquet",
    "smol_everyday": RAW_DIR / "smol_everyday.parquet",
}
PROVENANCE = {
    "ultrachat": {
        "dataset": "HuggingFaceH4/ultrachat_200k",
        "license": "mit",
        "url": "https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k/parquet/default/train_sft/0.parquet",
    },
    "magicoder": {
        "dataset": "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "license": "mit",
        "url": "https://huggingface.co/api/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K/parquet/default/train/0.parquet",
    },
    "glaive": {
        "dataset": "glaiveai/glaive-code-assistant",
        "license": "apache-2.0",
        "url": "https://huggingface.co/api/datasets/glaiveai/glaive-code-assistant/parquet/default/train/0.parquet",
    },
    "smol_everyday": {
        "dataset": "HuggingFaceTB/smoltalk",
        "config": "everyday-conversations",
        "license": "apache-2.0",
        "url": "https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk/parquet/everyday-conversations/train/0.parquet",
    },
}
_BAD_CODE = re.compile(r"https?://|www\.|as an ai language model|i'm sorry|i am sorry", re.IGNORECASE)


def clean_code(text: object) -> str:
    if not isinstance(text, str):
        return ""
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def good_code_pair(instruction: str, response: str) -> bool:
    if not instruction or not response:
        return False
    if len(instruction) < 30 or len(instruction) > 1200:
        return False
    if _BAD_PROMPT.search(instruction):
        return False
    if len(response) < 80 or len(response) > 2500:
        return False
    if response.count("\n") > 45:
        return False
    if not any(token in response for token in ("```", "def ", "import ", "public class", "int main")):
        return False
    if _BAD_CODE.search(response):
        return False
    return True


def conversation_pairs(path: Path, source: str, limit: int, rng: random.Random) -> List[dict]:
    if not path.exists():
        return []
    table = pq.read_table(path, columns=["messages"])
    rows: List[dict] = []
    for item in table.to_pylist():
        messages = item.get("messages") or []
        for index in range(len(messages) - 1):
            user = messages[index]
            assistant = messages[index + 1]
            if user.get("role") != "user" or assistant.get("role") != "assistant":
                continue
            instruction = clean(user.get("content"))
            response = clean(assistant.get("content"))
            if good_pair(instruction, response):
                rows.append(row(instruction, response, source))
    rng.shuffle(rows)
    return rows[:limit]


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
        response = clean_code(item.get("solution"))
        if good_code_pair(instruction, response):
            rows.append({"instruction": instruction, "response": response, "source": "magicoder"})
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
        response = clean_code(item.get("answer"))
        if good_code_pair(instruction, response):
            rows.append({"instruction": instruction, "response": response, "source": "glaive"})
    rng.shuffle(rows)
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build expanded HF SFT mix with chat and code data")
    parser.add_argument("--out-dir", type=Path, default=default_processed_dir())
    parser.add_argument("--technical-replay", type=int, default=2200)
    parser.add_argument("--smalltalk-replay", type=int, default=1500)
    parser.add_argument("--curated-natural", type=int, default=1800)
    parser.add_argument("--ultrachat", type=int, default=2500)
    parser.add_argument("--smol-everyday", type=int, default=800)
    parser.add_argument("--hf-smol", type=int, default=800)
    parser.add_argument("--hf-oasst", type=int, default=1500)
    parser.add_argument("--hf-dolly", type=int, default=1200)
    parser.add_argument("--magicoder", type=int, default=1200)
    parser.add_argument("--glaive", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train: List[dict] = []
    train.extend(sample_native("technical_replay", "sft_technical_train.jsonl", args.technical_replay, rng, out_dir))
    train.extend(sample_native("smalltalk_replay", "smalltalk_train.jsonl", args.smalltalk_replay, rng, out_dir))
    train.extend(sample_native("curated_natural", "natural_train.jsonl", args.curated_natural, rng, out_dir))
    train.extend(conversation_pairs(SOURCES["ultrachat"], "ultrachat", args.ultrachat, rng))
    train.extend(conversation_pairs(SOURCES["smol_everyday"], "smol_everyday", args.smol_everyday, rng))
    train.extend(smol_pairs(args.hf_smol, rng))
    train.extend(oasst_pairs(args.hf_oasst, rng))
    train.extend(dolly_pairs(args.hf_dolly, rng))
    train.extend(magicoder_pairs(args.magicoder, rng))
    train.extend(glaive_pairs(args.glaive, rng))
    train = dedupe_by_instruction(train)
    rng.shuffle(train)

    val = build_val(out_dir)
    write_jsonl(out_dir / "hf_expansion_train.jsonl", train)
    write_jsonl(out_dir / "hf_expansion_val.jsonl", val)
    (out_dir / "hf_expansion_sources.json").write_text(json.dumps(PROVENANCE, indent=2), encoding="utf-8")

    counts: Dict[str, int] = Counter(item.get("source", "unknown") for item in train)
    print(f"HF expansion train: {len(train):,} | " + " | ".join(f"{key}: {value}" for key, value in sorted(counts.items())))
    print(f"HF expansion validation: {len(val):,}")


if __name__ == "__main__":
    main()
