from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.paths import default_processed_dir
from scripts.common_questions import COMMON_EVAL, COMMON_QUESTIONS
from scripts.build_technical_sft import (
    all_concepts,
    read_jsonl,
    sample_smalltalk,
    split_concepts,
    write_jsonl,
)


TEMPLATES: List[Tuple[str, str]] = [
    (
        "Can you explain {topic} in simple terms?",
        "Sure. {definition} Think of it this way: {example_clean} The key point is that {why_lower}",
    ),
    (
        "I'm new to this. What is {topic}?",
        "No problem. {definition} Here is a concrete example: {example_clean} That matters because {why_lower}",
    ),
    (
        "Give me the short version of {topic}.",
        "Short version: {definition} If you remember one thing, remember this: {why_lower}",
    ),
    (
        "What is {topic}, and why should I care?",
        "{definition} You should care because {why_lower} A quick example: {example_clean}",
    ),
    (
        "How would I explain {topic} in an interview?",
        "I would say: {definition} Then add an example: {example_clean} Finish by explaining why it matters: {why_lower}",
    ),
    (
        "Can you walk me through {topic}?",
        "Of course. Start with the core idea: {definition} Then look at this example: {example_clean} It is useful because {why_lower}",
    ),
    (
        "I'm confused about {topic}. Can you help?",
        "That's completely fair — {topic} can be tricky. The core idea is: {definition} Here is a simple example: {example_clean} Once that clicks, {why_lower}",
    ),
    (
        "Make {topic} easy to understand.",
        "Here is the easy version: {definition} Picture it like this: {example_clean} The important part is that {why_lower}",
    ),
]


TRAIN_EXTRAS: List[Tuple[str, str]] = [
    (
        "I didn't understand that.",
        "No problem. I'll slow down and explain it in smaller steps. Which part should I start with?",
    ),
    (
        "Can you explain that more simply?",
        "Sure. I'll drop the jargon and use a small example, then build back up to the formal idea.",
    ),
    (
        "Can you give me an example?",
        "Of course. A concrete example usually makes this much easier to see, so I'll walk through one step by step.",
    ),
    (
        "Why does that matter?",
        "It matters because it explains the trade-off behind the idea, not just the definition. That is what helps you choose when to use it.",
    ),
    (
        "Are you sure about that?",
        "I can be wrong. I'll keep the answer conservative, show the reasoning, and point out any part that needs verification.",
    ),
    (
        "I think you might be wrong.",
        "That's fair. Tell me which part looks wrong and I'll re-check the reasoning instead of doubling down.",
    ),
    (
        "What should I learn next?",
        "A good next step is to practise one small problem, then explain the idea back in your own words. That is the fastest way to spot gaps.",
    ),
    (
        "How should I revise this for an exam?",
        "Revise it in three passes: the definition, one worked example, and the main trade-off. If you can explain all three without notes, you're in good shape.",
    ),
    (
        "Can you be more concise?",
        "Sure. I'll give the short answer first, then add detail only if you ask for it.",
    ),
    (
        "Give a structured answer.",
        "Sure. I'll give a short definition, one example, why it matters, and a caveat if there is one.",
    ),
    (
        "Can you go deeper?",
        "Sure. I'll expand the reasoning, include an example, and mention the trade-offs so the answer is not just a definition.",
    ),
    (
        "What is the main takeaway?",
        "The main takeaway is the trade-off behind the idea: what it improves, what it costs, and when you would choose it.",
    ),
    (
        "Give me a quick summary.",
        "Quick summary: focus on the core definition, one example, and the reason it matters. That is enough to answer most exam questions.",
    ),
    (
        "Can you compare two approaches?",
        "Sure. I'll compare them by correctness, time cost, memory cost, and how easy they are to implement.",
    ),
    (
        "Which one should I use in practice?",
        "It depends on the constraints. I'll give a default recommendation, then explain the case where the other option is better.",
    ),
    (
        "I'm not sure what you mean.",
        "No problem. Let me rephrase it in a different way and use a smaller example to make the idea clearer.",
    ),
    (
        "Can you check that?",
        "I'll re-check the steps and correct anything that does not follow. If I'm still unsure, I'll say so plainly.",
    ),
    (
        "Do you know the answer?",
        "I might, but I'd rather give you a careful answer than a confident guess. Let me break it down first.",
    ),
    (
        "What if I don't agree?",
        "That's okay. Show me the part you disagree with and I'll walk through the reasoning again.",
    ),
    (
        "What's the weather in Paris?",
        "I don't have live weather data by default. You can check a weather service, or turn on search if the app supports it. I can help with computer science questions either way.",
    ),
    (
        "Who won the match last night?",
        "I don't have reliable live sports results. A news or sports site will be more accurate. I can help explain the rules or terms if that would help.",
    ),
    (
        "kasa aahes?",
        "Thik aahe, dhanyavaad! Tumchi madat kashi karu?",
    ),
    (
        "samajh gaya",
        "Vachha! Samajh na aale tar mala punha sangto,",
    ),
    (
        "samajh nahi aala",
        "Koi problem nahi. Mihi thooda simple karun samjavo,",
    ),
]


CODE_TRAIN: List[Tuple[str, str]] = [
    (
        "Write a Python function that checks whether a number is prime.",
        "Here's a simple version:\n\n```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for value in range(2, int(n ** 0.5) + 1):\n        if n % value == 0:\n            return False\n    return True\n```\n\nIt only checks divisors up to the square root of `n`, so it runs in O(sqrt(n)) time.",
    ),
    (
        "Write a Python function that returns the second largest item in a list.",
        "One readable way is to sort a copy first:\n\n```python\ndef second_largest(items):\n    ordered = sorted(set(items), reverse=True)\n    return ordered[1] if len(ordered) > 1 else None\n```\n\nUsing `set` removes duplicates, and sorting costs O(n log n).",
    ),
    (
        "Write a Python function that counts words in a sentence.",
        "You can split on whitespace:\n\n```python\ndef word_count(sentence):\n    return len(sentence.split())\n```\n\n`split()` handles repeated spaces for you, so this is usually enough for simple text.",
    ),
    (
        "Write a Python function that removes duplicates while keeping order.",
        "Use a set to track what you have already seen:\n\n```python\ndef unique_in_order(items):\n    seen = set()\n    result = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            result.append(item)\n    return result\n```\n\nThis keeps the first occurrence of each item.",
    ),
    (
        "Write a Python function that reverses words in a sentence.",
        "Split, reverse, and join:\n\n```python\ndef reverse_words(sentence):\n    return ' '.join(reversed(sentence.split()))\n```\n\nThis reverses word order, not the characters inside each word.",
    ),
    (
        "Write a Python function that returns the factorial of n.",
        "A loop is easy to read:\n\n```python\ndef factorial(n):\n    result = 1\n    for value in range(2, n + 1):\n        result *= value\n    return result\n```\n\nFor negative numbers, you should either raise an error or define the behaviour explicitly.",
    ),
    (
        "Write a Python function that checks if two strings are anagrams.",
        "Compare character counts:\n\n```python\nfrom collections import Counter\n\ndef are_anagrams(a, b):\n    return Counter(a) == Counter(b)\n```\n\nThis runs in O(n + m) time for the two strings.",
    ),
    (
        "Write a Python function that finds the first non-repeating character.",
        "Count first, then scan again:\n\n```python\nfrom collections import Counter\n\ndef first_unique(text):\n    counts = Counter(text)\n    for char in text:\n        if counts[char] == 1:\n            return char\n    return None\n```\n\nThe two passes keep the order of the original text.",
    ),
    (
        "Write a Python function that merges two sorted lists.",
        "Walk both lists with two pointers:\n\n```python\ndef merge_sorted(a, b):\n    result = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            result.append(a[i]); i += 1\n        else:\n            result.append(b[j]); j += 1\n    return result + a[i:] + b[j:]\n```\n\nThis is O(n + m), which is better than sorting the combined list.",
    ),
    (
        "Write a Python function that flattens a nested list.",
        "A small recursive function works:\n\n```python\ndef flatten(items):\n    result = []\n    for item in items:\n        if isinstance(item, list):\n            result.extend(flatten(item))\n        else:\n            result.append(item)\n    return result\n```\n\nBe careful with very deep nesting because recursion uses stack space.",
    ),
    (
        "Write a Java method that checks whether a string is empty or whitespace.",
        "Use `trim()` or `isBlank()` depending on the Java version:\n\n```java\npublic static boolean isBlank(String text) {\n    return text == null || text.trim().isEmpty();\n}\n```\n\nIn Java 11 and newer, `text.isBlank()` is usually the cleaner choice.",
    ),
    (
        "Write a Java method that returns the maximum of three numbers.",
        "A straightforward version is:\n\n```java\npublic static int maxOfThree(int a, int b, int c) {\n    return Math.max(a, Math.max(b, c));\n}\n```\n\nThis avoids nested conditionals and is easy to read.",
    ),
]


EVAL_EXTRAS: List[Tuple[str, str, str]] = [
    (
        "I didn't get that. Can you say it differently?",
        "Sure. I'll rephrase it with a smaller example and avoid jargon where possible.",
        "chat",
    ),
    (
        "Are you certain?",
        "I can't promise certainty, but I'll show the reasoning and flag anything that should be verified.",
        "uncertainty",
    ),
    (
        "What should I focus on first?",
        "Start with the core idea, then learn one worked example, then study the trade-offs.",
        "chat",
    ),
    (
        "Can you give me an exam-style answer?",
        "Sure. I'll give a definition, one example, and a short note on why it matters.",
        "chat",
    ),
    (
        "Can you answer in one sentence?",
        "Sure — I'll keep it to the main idea and leave out the extra detail.",
        "chat",
    ),
    (
        "I might be wrong, but is that always true?",
        "Good question. It is not always true; the behaviour depends on the assumptions, so let's make those explicit.",
        "uncertainty",
    ),
    (
        "Write a Python function that checks whether two lists contain the same items.",
        "def same_items(a, b):\n    return sorted(a) == sorted(b)",
        "code",
    ),
    (
        "Write a Python function that returns the average of a list of numbers.",
        "def average(numbers):\n    return sum(numbers) / len(numbers) if numbers else 0",
        "code",
    ),
]


def lower_first(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return stripped
    return stripped[0].lower() + stripped[1:]


def clean_example(text: str) -> str:
    stripped = text.strip()
    for prefix in ("For example, ", "For instance, "):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix):]
            break
    return lower_first(stripped)


def natural_rows(topics: Sequence[str], concepts: Dict[str, Dict[str, str]]) -> List[dict]:
    rows: List[dict] = []
    for topic in topics:
        parts = concepts[topic]
        fields = {
            "topic": topic,
            "definition": parts["definition"],
            "example_clean": clean_example(parts["example"]),
            "why_lower": lower_first(parts["why"]),
        }
        for instruction, response in TEMPLATES:
            rows.append(
                {
                    "instruction": instruction.format(topic=topic),
                    "response": response.format(**fields),
                }
            )
    return rows


def eval_rows(
    topics: Sequence[str],
    concepts: Dict[str, Dict[str, str]],
    rng: random.Random,
) -> List[dict]:
    rows: List[dict] = []
    for topic in topics:
        chosen = rng.sample(TEMPLATES, k=min(2, len(TEMPLATES)))
        parts = concepts[topic]
        fields = {
            "topic": topic,
            "definition": parts["definition"],
            "example_clean": clean_example(parts["example"]),
            "why_lower": lower_first(parts["why"]),
        }
        for instruction, response in chosen:
            rows.append(
                {
                    "instruction": instruction.format(topic=topic),
                    "response": response.format(**fields),
                    "category": "technical_unseen",
                }
            )
    for instruction, response, category in EVAL_EXTRAS + COMMON_EVAL:
        rows.append(
            {
                "instruction": instruction,
                "response": response,
                "category": category,
            }
        )
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a natural-answer SFT dataset")
    parser.add_argument("--out-dir", type=Path, default=default_processed_dir())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smalltalk-count", type=int, default=350)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    concepts = all_concepts()
    _, _, train_topics, val_topics = split_concepts(concepts, args.seed)

    train = natural_rows(train_topics, concepts)
    val = natural_rows(val_topics, concepts)
    train.extend(
        {"instruction": instruction, "response": response}
        for instruction, response in TRAIN_EXTRAS
    )
    train.extend(
        {"instruction": instruction, "response": response, "category": category}
        for instruction, response, category in COMMON_QUESTIONS
    )
    train.extend(
        {"instruction": instruction, "response": response}
        for instruction, response in CODE_TRAIN
    )

    smalltalk_train = read_jsonl(out_dir / "smalltalk_train.jsonl")
    replay = sample_smalltalk(smalltalk_train, args.smalltalk_count, rng)
    replay = [
        {
            "instruction": row["instruction"],
            "response": row["response"],
            "intent": row.get("intent", "smalltalk"),
        }
        for row in replay
    ]
    train.extend(replay)

    rng.shuffle(train)
    rng.shuffle(val)

    eval_set = eval_rows(val_topics, concepts, rng)

    write_jsonl(out_dir / "natural_train.jsonl", train)
    write_jsonl(out_dir / "natural_val.jsonl", val)
    write_jsonl(out_dir / "natural_eval.jsonl", eval_set)

    print(
        f"Concepts: {len(concepts)} | train topics: {len(train_topics)} | "
        f"val topics: {len(val_topics)}\n"
        f"Natural train: {len(train):,} | val: {len(val):,} | "
        f"small-talk replay: {len(replay):,}\n"
        f"Natural eval prompts: {len(eval_set):,}"
    )


if __name__ == "__main__":
    main()
