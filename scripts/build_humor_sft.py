"""Build the humor SFT dataset and a fixed humor evaluation set.

The goal is generation, not retrieval: every training row asks for a joke and
the response is a joke.  Curated jokes and template-generated jokes are split
by joke id so validation measures held-out jokes, not memorised answers.
Technical and small-talk replay are mixed in to reduce forgetting.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.paths import default_processed_dir
from scripts.humor_jokes import all_humor_jokes, generate_coherent_jokes, generate_large_joke_corpus, load_curated

GENERIC_PROMPTS = [
    "Tell me a joke.",
    "Make me laugh.",
    "Say something funny.",
    "Give me a short joke.",
    "I want to hear a joke.",
    "Do you know any jokes?",
    "Tell me something funny.",
    "One joke, please.",
]

TOPIC_PROMPTS = [
    "Tell me a joke about {topic}.",
    "Make up a joke about {topic}.",
    "Invent a new joke about {topic}.",
    "Give me a {topic} joke.",
    "Say something funny about {topic}.",
    "I need a joke about {topic}.",
    "Can you invent a short {topic} joke?",
    "Tell me a brand-new joke about {topic}.",
]

TAG_TO_TOPIC = {
    "programming": "programming",
    "python": "Python",
    "java": "Java",
    "javascript": "JavaScript",
    "database": "databases",
    "recursion": "recursion",
    "bugs": "bugs",
    "ai": "AI",
    "network": "networking",
    "security": "security",
    "math": "math",
    "science": "science",
    "school": "school",
    "work": "work",
    "coffee": "coffee",
    "computer": "computers",
    "knock-knock": "knock-knock jokes",
}

PREFERRED_TAGS = [
    "python",
    "java",
    "javascript",
    "database",
    "recursion",
    "bugs",
    "ai",
    "network",
    "security",
    "math",
    "science",
    "school",
    "work",
    "coffee",
    "computer",
    "programming",
    "knock-knock",
]


def joke_topic(joke: dict) -> str:
    for tag in PREFERRED_TAGS:
        if tag in joke["tags"]:
            return TAG_TO_TOPIC[tag]
    return "everyday life"


def prompts_for(joke: dict, rng: random.Random, count: int = 4) -> List[str]:
    topic = joke_topic(joke)
    generic = rng.sample(GENERIC_PROMPTS, k=2)
    topic_prompts = rng.sample(TOPIC_PROMPTS, k=count - len(generic))
    topic_prompts = [prompt.format(topic=topic) for prompt in topic_prompts]
    prompts = generic + topic_prompts
    if not any("Invent" in prompt or "invent" in prompt or "brand-new" in prompt for prompt in prompts):
        prompts[-1] = "Invent a new joke about {topic}.".format(topic=topic)
    rng.shuffle(prompts)
    return prompts


def rows_for_jokes(jokes: Sequence[dict], rng: random.Random, count: int = 4) -> List[dict]:
    rows: List[dict] = []
    for joke in jokes:
        if joke["id"].startswith("curated-"):
            joke_count = 8
        elif joke["id"].startswith("large-"):
            joke_count = 2
        else:
            joke_count = count
        for prompt in prompts_for(joke, rng, joke_count):
            rows.append(
                {
                    "instruction": prompt,
                    "response": joke["text"],
                    "source": "humor",
                    "joke_id": joke["id"],
                    "tags": joke["tags"],
                }
            )
    return rows


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_replay(rows: Sequence[dict], count: int, rng: random.Random, source: str) -> List[dict]:
    if not rows or count <= 0:
        return []
    count = min(count, len(rows))
    chosen = rng.sample(list(rows), k=count)
    return [
        {
            "instruction": row["instruction"],
            "response": row["response"],
            "source": source,
        }
        for row in chosen
    ]


def build_eval() -> List[dict]:
    rows: List[dict] = []
    generic = [
        "Tell me a joke.",
        "Invent a joke.",
        "Make me laugh with something brand-new.",
        "Give me a joke you have never told before.",
        "Say something funny.",
        "Tell me a short joke.",
        "I need a laugh. Invent a joke.",
        "Surprise me with a joke.",
        "Can you make up a joke?",
        "Tell me a joke in one or two sentences.",
    ]
    topic_prompts = [
        "Invent a joke about programming.",
        "Tell me a new joke about Python.",
        "Make up a joke about databases.",
        "Invent a joke about recursion.",
        "Tell me a funny joke about bugs.",
        "Make up a joke about AI.",
        "Invent a joke about networking.",
        "Tell me a joke about math.",
        "Make up a joke about school.",
        "Invent a joke about coffee.",
        "Tell me a brand-new joke about computers.",
        "Make up a short joke about security.",
        "Invent a joke about a robot and a coffee machine.",
        "Tell me a joke about a programmer who hates Mondays.",
        "Make up a joke about a database that joins a gym.",
        "Invent a joke about a bug that goes to therapy.",
        "Tell me a joke about a router with no sense of direction.",
        "Make up a joke about a password that forgets everything.",
        "Invent a joke about a student and a deadline.",
        "Tell me a joke about an AI that tells bad jokes.",
    ]
    for prompt in generic:
        rows.append({"instruction": prompt, "category": "humor_generic"})
    for prompt in topic_prompts:
        rows.append({"instruction": prompt, "category": "humor_topic"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=default_processed_dir())
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-category", type=int, default=20)
    parser.add_argument("--technical-replay", type=int, default=300)
    parser.add_argument("--smalltalk-replay", type=int, default=300)
    parser.add_argument(
        "--curated-only",
        action="store_true",
        help="Train only on the human-written joke bank (no template jokes).",
    )
    parser.add_argument(
        "--coherent",
        action="store_true",
        help="Use curated jokes plus grammatical single-template jokes.",
    )
    parser.add_argument(
        "--large",
        action="store_true",
        help="Use a large category-consistent generated joke corpus.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    if args.large:
        jokes = load_curated() + generate_large_joke_corpus(
            per_category=args.per_category, seed=args.seed + 2
        )
    elif args.coherent:
        jokes = load_curated() + generate_coherent_jokes(
            per_category=args.per_category, seed=args.seed + 1
        )
    elif args.curated_only:
        jokes = load_curated()
    else:
        jokes = all_humor_jokes(per_category=args.per_category, seed=args.seed)
    rng.shuffle(jokes)
    val_count = max(1, int(len(jokes) * 0.15))
    val_jokes = jokes[:val_count]
    train_jokes = jokes[val_count:]

    humor_train = rows_for_jokes(train_jokes, rng, count=4)
    humor_val = rows_for_jokes(val_jokes, rng, count=4)

    technical_path = out_dir / "sft_technical_train.jsonl"
    if not technical_path.exists():
        technical_path = out_dir / "technical_train.jsonl"
    smalltalk_path = out_dir / "smalltalk_train.jsonl"
    technical = read_jsonl(technical_path)
    smalltalk = read_jsonl(smalltalk_path)
    if not technical or not smalltalk:
        raise FileNotFoundError(
            "Replay data is missing. Run build_technical_sft.py and "
            "build_smalltalk_data.py first."
        )

    technical_replay = sample_replay(technical, args.technical_replay, rng, "technical_replay")
    smalltalk_replay = sample_replay(smalltalk, args.smalltalk_replay, rng, "smalltalk_replay")
    combined_train = humor_train + technical_replay + smalltalk_replay
    rng.shuffle(combined_train)

    smalltalk_val = read_jsonl(out_dir / "smalltalk_val.jsonl")
    combined_val = (
        humor_val
        + sample_replay(technical, min(60, len(technical)), rng, "technical_replay")
        + sample_replay(smalltalk_val, min(60, len(smalltalk_val)), rng, "smalltalk_replay")
    )
    rng.shuffle(combined_val)

    write_jsonl(out_dir / "humor_train.jsonl", humor_train)
    write_jsonl(out_dir / "humor_val.jsonl", humor_val)
    write_jsonl(out_dir / "sft_humor_train.jsonl", combined_train)
    write_jsonl(out_dir / "sft_humor_val.jsonl", combined_val)
    write_jsonl(out_dir / "humor_eval.jsonl", build_eval())

    print(
        f"Base jokes: {len(jokes):,} | train jokes: {len(train_jokes):,} | "
        f"held-out jokes: {len(val_jokes):,}\n"
        f"Humor train rows: {len(humor_train):,} | val rows: {len(humor_val):,}\n"
        f"Technical replay: {len(technical_replay):,} | small-talk replay: {len(smalltalk_replay):,}\n"
        f"Combined train: {len(combined_train):,} | val: {len(combined_val):,}\n"
        f"Humor eval prompts: {len(build_eval()):,}"
    )


if __name__ == "__main__":
    main()
