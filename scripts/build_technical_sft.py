"""Build the technical SFT v3 dataset and a fixed chat evaluation set.

The dataset combines:

1. The original curated technical concepts in ``build_sft_data.py``.
2. A larger authored concept bank in ``technical_concepts.py``.
3. A controlled sample of small-talk examples so the model does not forget
   how to hold a simple conversation.

Each concept is turned into short answers from several prompt templates.
Validation is split by concept, so held-out questions measure unseen topics
instead of memorised answers.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.paths import default_processed_dir
from scripts.build_sft_data import CONCEPTS, EXTRA_EXAMPLES
from scripts.technical_concepts import TECHNICAL_CONCEPTS

Variant = Tuple[str, str]  # template, response mode


PROTECTED_TOPICS = {
    "the CAP theorem",
    "recursion versus iteration",
    "binary search",
    "a database index",
    "polymorphism in Java",
    "deadlock",
    "processes and threads",
    "SQL joins",
    "Big O notation",
    "dynamic programming",
}

KNOWN_FAILURE_TOPICS = [
    "the CAP theorem",
    "recursion versus iteration",
    "binary search",
    "dynamic programming",
]

CODE_EVAL = [
    (
        "Write a Python function that adds two numbers.",
        "def add(a, b):\n    return a + b",
    ),
    (
        "Write a Python function that returns the larger of two numbers.",
        "def larger(a, b):\n    return a if a > b else b",
    ),
    (
        "Write a Python function that reverses a string.",
        "def reverse(text):\n    return text[::-1]",
    ),
    (
        "Write a Python loop that prints the numbers from 1 to 5.",
        "for number in range(1, 6):\n    print(number)",
    ),
    (
        "Write a Python function that returns the sum of a list of numbers.",
        "def total(numbers):\n    return sum(numbers)",
    ),
    (
        "Write a Python function that checks whether a number is even.",
        "def is_even(number):\n    return number % 2 == 0",
    ),
    (
        "Write a Python function that returns the factorial of n.",
        "def factorial(n):\n    result = 1\n    for value in range(1, n + 1):\n        result *= value\n    return result",
    ),
    (
        "Write a Python function that finds the largest item in a list.",
        "def largest(items):\n    return max(items)",
    ),
    (
        "Write a Python function that checks whether a string is a palindrome.",
        "def is_palindrome(text):\n    return text == text[::-1]",
    ),
    (
        "Write a Python function that counts the vowels in a string.",
        "def count_vowels(text):\n    return sum(1 for char in text.lower() if char in 'aeiou')",
    ),
]


def _normalise(parts) -> Dict[str, str]:
    if isinstance(parts, dict):
        return {
            "definition": parts["definition"].strip(),
            "example": parts["example"].strip(),
            "why": parts["why"].strip(),
        }
    definition, example, why = parts
    return {
        "definition": definition.strip(),
        "example": example.strip(),
        "why": why.strip(),
    }


def all_concepts() -> Dict[str, Dict[str, str]]:
    concepts: Dict[str, Dict[str, str]] = {}
    for topic, parts in {**CONCEPTS, **TECHNICAL_CONCEPTS}.items():
        concepts[topic] = _normalise(parts)
    return concepts


TEMPLATES = [
    ("What is {topic}?", "{definition} {why}"),
    ("Explain {topic} in simple terms.", "{definition} {example}"),
    ("Define {topic}.", "{definition}"),
    ("Tell me about {topic}.", "{definition} {example}"),
    ("Why is {topic} important?", "{why} {definition}"),
    ("What should I remember about {topic}?", "{definition} {why}"),
    ("Summarize {topic} in two sentences.", "{definition} {why}"),
    ("How would you describe {topic} in an interview?", "{definition} {example} {why}"),
]


def concept_examples(topic: str, parts: Dict[str, str]) -> List[dict]:
    rows: List[dict] = []
    for template, response_template in TEMPLATES:
        rows.append(
            {
                "instruction": template.format(topic=topic),
                "response": response_template.format(**parts),
            }
        )
    return rows


def dedupe_by_instruction(rows: Sequence[dict]) -> List[dict]:
    seen = set()
    unique: List[dict] = []
    for row in rows:
        key = row["instruction"]
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_concepts(
    concepts: Dict[str, Dict[str, str]], seed: int
) -> Tuple[List[dict], List[dict], List[str], List[str]]:
    rng = random.Random(seed)
    topics = list(concepts)
    rng.shuffle(topics)
    val_target = max(1, int(len(topics) * 0.1))
    val_topics = [topic for topic in topics if topic not in PROTECTED_TOPICS][:val_target]
    val_set = set(val_topics)
    train_topics = [topic for topic in topics if topic not in val_set]
    val_topics = [topic for topic in topics if topic in val_set]

    train: List[dict] = []
    val: List[dict] = []
    for topic in train_topics:
        train.extend(concept_examples(topic, concepts[topic]))
    for topic in val_topics:
        val.extend(concept_examples(topic, concepts[topic]))
    return train, val, train_topics, val_topics


def sample_smalltalk(
    rows: Sequence[dict], count: int, rng: random.Random
) -> List[dict]:
    if not rows or count <= 0:
        return []
    count = min(count, len(rows))
    by_intent: Dict[str, List[dict]] = {}
    for row in rows:
        by_intent.setdefault(row.get("intent", "smalltalk"), []).append(row)
    for group in by_intent.values():
        rng.shuffle(group)

    selected: List[dict] = []
    intents = list(by_intent)
    rng.shuffle(intents)
    while len(selected) < count:
        progressed = False
        for intent in intents:
            group = by_intent[intent]
            if group:
                selected.append(group.pop())
                progressed = True
                if len(selected) >= count:
                    break
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def build_eval(
    concepts: Dict[str, Dict[str, str]],
    val_topics: Sequence[str],
    known_topics: Sequence[str],
    smalltalk_val: Sequence[dict],
    seed: int,
) -> List[dict]:
    rows: List[dict] = []
    rng = random.Random(seed)
    for topic in list(val_topics) + [t for t in known_topics if t in concepts]:
        examples = concept_examples(topic, concepts[topic])
        chosen = rng.sample(examples, k=min(2, len(examples)))
        for row in chosen:
            rows.append(
                {
                    **row,
                    "category": "technical_unseen"
                    if topic in val_topics
                    else "technical_seen",
                }
            )
    for row in sample_smalltalk(smalltalk_val, 20, rng):
        rows.append(
            {
                "instruction": row["instruction"],
                "response": row["response"],
                "category": "smalltalk",
            }
        )
    for instruction, response in CODE_EVAL:
        rows.append(
            {
                "instruction": instruction,
                "response": response,
                "category": "code",
            }
        )
    rng.shuffle(rows)
    return dedupe_by_instruction(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=default_processed_dir())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smalltalk-ratio",
        type=float,
        default=0.25,
        help="Small-talk replay as a fraction of the technical training set.",
    )
    parser.add_argument(
        "--smalltalk-val-count",
        type=int,
        default=80,
        help="Small-talk examples mixed into the validation file.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    concepts = all_concepts()
    train, val, train_topics, val_topics = split_concepts(concepts, args.seed)

    extras = list(EXTRA_EXAMPLES)
    rng.shuffle(extras)
    extra_split = max(1, int(len(extras) * 0.1))
    train.extend(
        {"instruction": instruction, "response": response}
        for instruction, response in extras[extra_split:]
    )
    val.extend(
        {"instruction": instruction, "response": response}
        for instruction, response in extras[:extra_split]
    )

    train = dedupe_by_instruction(train)
    val = dedupe_by_instruction(val)
    rng.shuffle(train)
    rng.shuffle(val)

    smalltalk_train = read_jsonl(out_dir / "smalltalk_train.jsonl")
    smalltalk_val = read_jsonl(out_dir / "smalltalk_val.jsonl")
    if not smalltalk_train or not smalltalk_val:
        raise FileNotFoundError(
            "Small-talk data is missing. Run scripts/build_smalltalk_data.py first."
        )

    replay_count = int(len(train) * max(0.0, args.smalltalk_ratio))
    replay = sample_smalltalk(smalltalk_train, replay_count, rng)
    replay = [
        {**row, "intent": row.get("intent", "smalltalk"), "source": "smalltalk_replay"}
        for row in replay
    ]
    smalltalk_val_rows = sample_smalltalk(
        smalltalk_val, args.smalltalk_val_count, rng
    )
    smalltalk_val_rows = [
        {**row, "intent": row.get("intent", "smalltalk"), "source": "smalltalk_val"}
        for row in smalltalk_val_rows
    ]

    combined_train = train + replay
    combined_val = val + smalltalk_val_rows
    rng.shuffle(combined_train)
    rng.shuffle(combined_val)

    write_jsonl(out_dir / "technical_train.jsonl", train)
    write_jsonl(out_dir / "technical_val.jsonl", val)
    write_jsonl(out_dir / "sft_technical_train.jsonl", combined_train)
    write_jsonl(out_dir / "sft_technical_val.jsonl", combined_val)

    eval_rows = build_eval(
        concepts,
        val_topics,
        KNOWN_FAILURE_TOPICS,
        smalltalk_val,
        args.seed,
    )
    write_jsonl(out_dir / "technical_eval.jsonl", eval_rows)

    print(
        f"Concepts: {len(concepts)} | train topics: {len(train_topics)} | "
        f"val topics: {len(val_topics)}\n"
        f"Technical train: {len(train):,} | val: {len(val):,}\n"
        f"Small-talk replay: {len(replay):,} "
        f"({len(replay) / max(1, len(combined_train)):.0%} of training)\n"
        f"Combined train: {len(combined_train):,} | val: {len(combined_val):,}\n"
        f"Eval prompts: {len(eval_rows):,} -> {out_dir / 'technical_eval.jsonl'}"
    )


if __name__ == "__main__":
    main()
