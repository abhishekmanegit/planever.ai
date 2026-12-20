"""Fetch openly licensed educational text from Wikipedia.

Wikipedia text is licensed under CC BY-SA 4.0.  We store attribution in
``data/raw/wikipedia/ATTRIBUTION.md`` and keep the corpus modest.

Usage:
    python scripts/fetch_wikipedia.py --max-articles 120 --max-chars 20000
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

USER_AGENT = "AbhiAI-Educational/0.1 (local student research project)"

TOPICS: List[str] = [
    # Programming languages & paradigms
    "Java (programming language)", "Python (programming language)",
    "C (programming language)", "C++", "JavaScript", "SQL",
    "Programming language", "Object-oriented programming",
    "Functional programming", "Imperative programming", "Computer programming",
    "Data type", "Control flow", "Variable (computer science)",
    "Pointer (computer programming)", "Memory management",
    "Garbage collection (computer science)", "Exception handling",
    "Modular programming", "Recursion (computer science)",
    # OOP
    "Polymorphism (computer science)", "Inheritance (object-oriented programming)",
    "Encapsulation (computer programming)", "Class (computer programming)",
    "Interface (computing)", "Method (computer programming)",
    # DSA
    "Data structure", "Algorithm", "Array (data structure)", "Linked list",
    "Stack (abstract data type)", "Queue (abstract data type)",
    "Binary search tree", "Hash table", "Heap (data structure)",
    "Graph (abstract data type)", "Sorting algorithm", "Quicksort",
    "Merge sort", "Binary search algorithm", "Big O notation",
    "Dynamic programming", "Greedy algorithm", "Tree (data structure)",
    "Breadth-first search", "Depth-first search", "Time complexity",
    "Space complexity", "Priority queue", "Trie",
    # DBMS
    "Database", "Relational database", "Database normalization",
    "ACID", "Entity–relationship model", "Database transaction",
    "NoSQL", "Database index", "Query optimization", "Relational algebra",
    "Primary key", "Foreign key", "Join (SQL)", "Stored procedure",
    "Database management system", "SQL", "Normal form",
    # Operating systems
    "Operating system", "Process (computing)", "Thread (computing)",
    "Scheduling (computing)", "Deadlock", "Virtual memory", "Paging",
    "File system", "Kernel (operating system)", "System call",
    "Context switch", "Inter-process communication", "Mutex",
    "Semaphore (programming)", "Race condition", "Cache (computing)",
    "Computer architecture", "Central processing unit", "Computer memory",
    # Networks
    "Computer network", "OSI model", "Internet protocol suite",
    "Transmission Control Protocol", "Internet Protocol", "HTTP",
    "Domain Name System", "Network topology", "IP address", "Router (computing)",
    "Ethernet", "Wi-Fi", "Client–server model", "Packet switching",
    # Software engineering
    "Software engineering", "Software development life cycle",
    "Agile software development", "Version control", "Git",
    "Software testing", "Unit testing", "Design pattern",
    "Software design", "Requirements engineering", "Software architecture",
    "Code review", "Continuous integration", "DevOps",
    "Scrum (software development)", "Kanban", "Project management",
    # Math & theory
    "Computer science", "Binary number", "Boolean algebra",
    "Discrete mathematics", "Linear algebra", "Calculus", "Probability",
    "Statistics", "Matrix (mathematics)", "Set theory", "Graph theory",
    "Number theory", "Combinatorics", "Mathematical induction",
    "Computational complexity theory", "Propositional calculus",
    # AI / ML
    "Machine learning", "Artificial intelligence",
    "Neural network (machine learning)", "Deep learning",
    "Natural language processing",
    "Transformer (deep learning architecture)", "Backpropagation",
    "Gradient descent", "Cross-entropy", "Softmax function",
    "Regularization (mathematics)", "Overfitting",
    "Training, validation, and test data sets", "Large language model",
    # Web & tooling
    "Web development", "Front-end web development",
    "Back-end web development", "React (software)", "Node.js",
    "Representational state transfer", "JSON", "HTML", "CSS",
    "Application programming interface", "Compiler", "Interpreter (computing)",
    "Integrated development environment",
    # Security
    "Computer security", "Cryptography", "Public-key cryptography",
    "Hash function", "Computer virus", "Firewall (computing)",
    "Transport Layer Security",
    # College / career
    "Curriculum", "Engineering education", "Internship",
    "Job interview", "Problem solving", "Time management",
    "Study skills", "Technical writing",
]


def fetch_batch(titles: List[str], max_chars: int) -> Dict[str, str]:
    """Fetch full plaintext extracts.

    MediaWiki's TextExtracts extension returns only one full article per
    request, so we request titles one at a time.
    """
    results: Dict[str, str] = {}
    for title in titles:
        params = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "explaintext": "1",
            "redirects": "1",
            "titles": title,
        }
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        payload = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    wait = 3.0 * (attempt + 1)
                    print(f"  rate limited on {title!r}; waiting {wait:.0f}s")
                    time.sleep(wait)
                else:
                    print(f"  failed {title!r}: {exc}")
                    break
            except Exception as exc:  # noqa: BLE001
                print(f"  failed {title!r}: {exc}")
                break
        if payload is None:
            continue

        for page in payload.get("query", {}).get("pages", {}).values():
            canonical = page.get("title", title)
            extract = page.get("extract", "")
            if extract:
                results[canonical] = extract[:max_chars]
        time.sleep(0.4)
    return results


def clean_extract(text: str) -> str:
    # Drop reference / navigation sections.
    for marker in (
        "\nReferences\n", "\nSee also\n", "\nFurther reading\n",
        "\nExternal links\n", "\nNotes\n", "\nBibliography\n",
    ):
        if marker in text:
            text = text.split(marker, 1)[0]
    # Normalise headings and whitespace.
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip()


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return slug[:80] or "article"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/raw/wikipedia")
    parser.add_argument("--max-articles", type=int, default=120)
    parser.add_argument("--max-chars", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    attribution_path = out_dir / "attribution.json"
    existing = []
    if attribution_path.exists():
        try:
            existing = json.loads(attribution_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    by_file = {item["file"]: item for item in existing}

    titles = [
        title
        for title in TOPICS[: args.max_articles]
        if not (out_dir / f"{slugify(title)}.txt").exists()
    ]
    if not titles:
        print("All requested articles are already downloaded.")
    written = 0

    for start in range(0, len(titles), args.batch_size):
        batch = titles[start:start + args.batch_size]
        try:
            pages = fetch_batch(batch, args.max_chars)
        except Exception as exc:  # noqa: BLE001 - network is best-effort
            print(f"Batch failed ({batch[:2]}...): {exc}")
            continue

        for title, extract in pages.items():
            cleaned = clean_extract(extract)
            if len(cleaned) < 200:
                continue
            path = out_dir / f"{slugify(title)}.txt"
            path.write_text(cleaned, encoding="utf-8")
            by_file[path.name] = {
                "title": title,
                "file": path.name,
                "url": "https://en.wikipedia.org/wiki/"
                + urllib.parse.quote(title.replace(" ", "_")),
                "license": "CC BY-SA 4.0",
            }
            written += 1
        print(f"Processed {min(start + args.batch_size, len(titles))}/{len(titles)} topics")
        time.sleep(0.5)

    attribution = sorted(by_file.values(), key=lambda item: item["title"])
    attribution_path.write_text(
        json.dumps(attribution, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Wikipedia corpus attribution",
        "",
        "The text files in this directory were retrieved from Wikipedia and are",
        "licensed under **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/).",
        "They are used here as educational training data. If you redistribute a",
        "model trained on this corpus, keep this attribution and share alike.",
        "",
        "| Article | Source | License |",
        "| --- | --- | --- |",
    ]
    for item in attribution:
        lines.append(f"| {item['title']} | {item['url']} | {item['license']} |")
    (out_dir / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {written} articles to {out_dir}")


if __name__ == "__main__":
    main()
