"""Generate a tiny, deterministic synthetic corpus for pipeline smoke tests.

This is NOT the real training corpus.  It is deliberately small and
repetitive so that tokenizer training, preprocessing, model training, and
generation can be verified in seconds on a CPU.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

TOPICS = {
    "arrays": [
        "An array stores elements in contiguous memory and supports O(1) access by index.",
        "Inserting into the middle of an array costs O(n) because later elements must shift.",
        "Arrays have good cache locality, which often makes them faster than linked lists.",
    ],
    "linked lists": [
        "A linked list stores nodes connected by pointers.",
        "Inserting after a known node is O(1), but finding a node is O(n).",
        "A doubly linked list stores both next and previous pointers.",
    ],
    "stacks": [
        "A stack follows last-in, first-out order.",
        "Push adds an element and pop removes the most recent element.",
        "Stacks are used for function calls, undo systems, and depth-first search.",
    ],
    "queues": [
        "A queue follows first-in, first-out order.",
        "Enqueue adds to the rear and dequeue removes from the front.",
        "Breadth-first search uses a queue to explore level by level.",
    ],
    "hash tables": [
        "A hash table maps keys to values using a hash function.",
        "Collisions are handled by chaining or open addressing.",
        "Average lookup and insertion are O(1) when the load factor is controlled.",
    ],
    "binary search trees": [
        "A binary search tree keeps smaller keys on the left and larger keys on the right.",
        "Search takes O(log n) time when the tree is balanced.",
        "An unbalanced tree can degenerate into a linked list.",
    ],
    "graphs": [
        "A graph consists of vertices and edges.",
        "Breadth-first search finds shortest paths in unweighted graphs.",
        "Depth-first search explores as far as possible before backtracking.",
    ],
    "sorting": [
        "Merge sort divides the array, sorts each half, and merges the results.",
        "Merge sort runs in O(n log n) time and uses O(n) extra space.",
        "Quicksort is fast in practice but has an O(n^2) worst case.",
    ],
    "dynamic programming": [
        "Dynamic programming solves problems with overlapping subproblems.",
        "Memoisation caches recursive results and tabulation fills a table iteratively.",
        "The knapsack problem and longest common subsequence are classic examples.",
    ],
    "Java": [
        "Java is a statically typed object-oriented language that runs on the JVM.",
        "Encapsulation hides internal state behind a controlled interface.",
        "Polymorphism lets one interface refer to multiple implementations.",
    ],
    "Python": [
        "Python is a dynamically typed language with readable syntax.",
        "Lists are mutable sequences and tuples are immutable sequences.",
        "Generators produce values lazily with the yield keyword.",
    ],
    "C and C++": [
        "C provides low-level memory access through pointers.",
        "C++ adds classes, templates, and object-oriented programming to C.",
        "Manual memory management requires care to avoid leaks and dangling pointers.",
    ],
    "SQL": [
        "SQL is a declarative language for querying relational databases.",
        "A primary key uniquely identifies each row and cannot be null.",
        "A join combines rows from two tables using a related column.",
    ],
    "databases": [
        "Normalisation reduces redundancy and update anomalies.",
        "ACID stands for atomicity, consistency, isolation, and durability.",
        "An index speeds up reads but adds storage and write overhead.",
    ],
    "operating systems": [
        "An operating system manages processes, memory, files, and devices.",
        "A process has its own address space, while threads share memory.",
        "Virtual memory maps virtual pages to physical frames.",
    ],
    "networks": [
        "The OSI model describes networking in seven layers.",
        "TCP is reliable and connection-oriented, while UDP is connectionless.",
        "DNS translates domain names into IP addresses.",
    ],
    "software engineering": [
        "Software engineering covers requirements, design, implementation, testing, and maintenance.",
        "Low coupling and high cohesion make modules easier to maintain.",
        "Version control tracks changes and enables collaboration.",
    ],
    "mathematics": [
        "Discrete mathematics studies countable structures such as sets and graphs.",
        "A derivative measures the instantaneous rate of change.",
        "Gradient descent moves parameters in the direction that reduces loss.",
    ],
    "machine learning": [
        "A neural network learns patterns by adjusting weights with gradients.",
        "Overfitting means low training loss but poor validation performance.",
        "Cross-entropy measures the difference between predicted and true distributions.",
    ],
    "placements": [
        "A placement plan should balance data structures, core subjects, projects, and communication.",
        "In an interview, restate the problem and discuss constraints before coding.",
        "Mock interviews reveal gaps and reduce anxiety.",
    ],
}

PREFIXES = [
    "For a college student, ",
    "A useful way to remember this is that ",
    "In practice, ",
    "When revising, note that ",
    "A common exam point is that ",
    "In a technical interview, ",
]


def generate_text() -> str:
    rng = random.Random(7)
    blocks = []
    for round_index in range(6):
        for topic, sentences in TOPICS.items():
            shuffled = list(sentences)
            rng.shuffle(shuffled)
            prefix = PREFIXES[(round_index + len(topic)) % len(PREFIXES)]
            paragraph = prefix + " ".join(shuffled)
            blocks.append(f"{topic.title()} ({round_index + 1})\n{paragraph}")

            question = f"What should a student know about {topic}?"
            answer = " ".join(sentences)
            blocks.append(f"Question: {question}\nAnswer: {answer}")

    blocks.append(
        "A study plan should be specific and measurable. "
        "For example, spend six weeks on data structures, four weeks on core "
        "subjects, and two weeks on mock interviews. Review mistakes weekly."
    )
    return "\n\n".join(blocks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the tiny smoke-test corpus")
    parser.add_argument("--out-dir", default="tests/fixtures/tiny_raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text = generate_text()
    (out_dir / "tiny_corpus.txt").write_text(text, encoding="utf-8")
    (out_dir / "ATTRIBUTION.md").write_text(
        "# Tiny synthetic corpus\n\n"
        "This file was generated by `scripts/make_tiny_corpus.py` for testing.\n"
        "It contains original synthetic text and is not the real training corpus.\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(text):,} characters to {out_dir / 'tiny_corpus.txt'}")


if __name__ == "__main__":
    main()
