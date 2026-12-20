"""Joke pools for the humor SFT experiment.

The curated bank in ``data/jokes.json`` gives us human-written examples.  The
template pool below adds more combinations so the model sees the *shape* of a
joke rather than only a fixed list.  These are training seeds, not a runtime
retrieval database.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
JOKE_PATH = ROOT / "data" / "jokes.json"

CATEGORY_SPECS: Dict[str, Dict[str, object]] = {
    "programming": {
        "tags": ["programming"],
        "subjects": [
            "programmer",
            "developer",
            "software engineer",
            "Python programmer",
            "Java developer",
            "JavaScript developer",
            "code reviewer",
            "intern",
            "QA engineer",
            "open-source maintainer",
            "compiler",
            "function",
            "algorithm",
            "variable",
            "class",
        ],
        "actions": [
            "go to therapy",
            "stay up all night",
            "quit",
            "go broke",
            "get promoted",
            "take a vacation",
            "run away",
            "hide",
            "celebrate",
            "apologize",
            "start a band",
            "order a coffee",
            "refuse to merge",
            "bring a ladder to work",
            "go back to school",
        ],
        "reasons": [
            "too many open tabs",
            "a cache full of regrets",
            "an unresolved merge conflict",
            "too many dependencies",
            "a fear of commitment",
            "an undefined variable named feelings",
            "a null pointer where its heart should be",
            "an infinite loop of overtime",
            "too many arguments",
            "a missing return statement",
            "a stack overflow",
            "a semicolon it could never find",
            "a class conflict",
            "an unhandled exception",
            "a broken build",
            "a feature that became a bug",
        ],
    },
    "computer": {
        "tags": ["computer"],
        "subjects": [
            "computer",
            "laptop",
            "desktop",
            "keyboard",
            "mouse",
            "monitor",
            "printer",
            "router",
            "server",
            "GPU",
            "CPU",
            "hard drive",
            "battery",
            "webcam",
            "speaker",
        ],
        "actions": [
            "go to therapy",
            "stay up all night",
            "quit",
            "go broke",
            "get promoted",
            "take a vacation",
            "run away",
            "hide",
            "celebrate",
            "apologize",
            "start a band",
            "order a coffee",
            "refuse to merge",
            "bring a ladder to work",
            "go back to school",
        ],
        "reasons": [
            "too many bytes",
            "a virus with a sense of humor",
            "a blue screen of feelings",
            "a missing power cable",
            "a hard drive full of memories",
            "a fan that would not stop spinning",
            "too much RAM and not enough plans",
            "a Windows update at the worst time",
            "a keyboard with sticky keys",
            "a mouse that kept clicking",
            "a cloud that would not sync",
            "a battery at one percent",
            "a cursor with no direction",
            "a background process named anxiety",
            "a speaker that lost its voice",
            "a screen full of pop-ups",
        ],
    },
    "database": {
        "tags": ["database"],
        "subjects": [
            "database",
            "SQL query",
            "NoSQL database",
            "table",
            "index",
            "primary key",
            "transaction",
            "DBA",
            "data warehouse",
            "cache",
            "row",
            "column",
            "foreign key",
            "view",
            "schema",
        ],
        "actions": [
            "go to therapy",
            "stay up all night",
            "quit",
            "go broke",
            "get promoted",
            "take a vacation",
            "run away",
            "hide",
            "celebrate",
            "apologize",
            "start a band",
            "order a coffee",
            "refuse to merge",
            "bring a ladder to work",
            "go back to school",
        ],
        "reasons": [
            "too many tables",
            "an inner join it could not handle",
            "a missing primary key",
            "a one-to-many relationship",
            "a rollback it never saw coming",
            "a query with no WHERE clause",
            "a deadlock in its heart",
            "a backup plan that was not backed up",
            "an index that pointed nowhere",
            "a commit it could not commit to",
            "a NULL value where trust should be",
            "a duplicate row of feelings",
            "a foreign key in a strange land",
            "a transaction that would not roll back",
            "a schema with no boundaries",
            "a cache that remembered too much",
        ],
    },
    "bugs": {
        "tags": ["bugs"],
        "subjects": [
            "bug",
            "software bug",
            "edge case",
            "exception",
            "stack trace",
            "debugger",
            "test case",
            "crash",
            "warning",
            "log file",
            "breakpoint",
            "stack frame",
            "assertion",
            "race condition",
            "regression",
        ],
        "actions": [
            "go to therapy",
            "stay up all night",
            "quit",
            "go broke",
            "get promoted",
            "take a vacation",
            "run away",
            "hide",
            "celebrate",
            "apologize",
            "start a band",
            "order a coffee",
            "refuse to merge",
            "bring a ladder to work",
            "go back to school",
        ],
        "reasons": [
            "a breakpoint it could not break",
            "a stack trace with no exit",
            "a test case it kept failing",
            "an edge case on the edge",
            "a feature disguised as a bug",
            "a debugger that would not stop asking why",
            "a reproduction step it could not reproduce",
            "a patch that patched nothing",
            "a warning it ignored",
            "a log full of secrets",
            "a null reference to reality",
            "a typo with confidence",
            "a race condition it could not win",
            "a regression it kept returning to",
            "an assertion that was not so sure",
            "a crash it called a feature",
        ],
    },
    "ai": {
        "tags": ["ai"],
        "subjects": [
            "AI model",
            "neural network",
            "robot",
            "chatbot",
            "machine learning model",
            "training loop",
            "dataset",
            "GPU cluster",
            "language model",
            "embedding",
            "classifier",
            "agent",
            "perceptron",
            "transformer",
            "loss function",
        ],
        "actions": [
            "go to therapy",
            "stay up all night",
            "quit",
            "go broke",
            "get promoted",
            "take a vacation",
            "run away",
            "hide",
            "celebrate",
            "apologize",
            "start a band",
            "order a coffee",
            "refuse to merge",
            "bring a ladder to work",
            "go back to school",
        ],
        "reasons": [
            "too many hidden layers",
            "a training set full of dad jokes",
            "a gradient that vanished",
            "a model that overfit to sadness",
            "too many parameters and not enough feelings",
            "a loss function it could not minimize",
            "a prompt it could not refuse",
            "a robot friend who would not recharge",
            "a dataset of bad puns",
            "an epoch that never ended",
            "a token it could not predict",
            "an attention span of one token",
            "a reward model with bad taste",
            "a benchmark it kept gaming",
            "a context window with no view",
            "an inference that took all night",
        ],
    },
    "network": {
        "tags": ["network", "security"],
        "subjects": [
            "router",
            "server",
            "firewall",
            "password",
            "VPN",
            "packet",
            "DNS server",
            "hacker",
            "phishing email",
            "network cable",
            "proxy",
            "load balancer",
            "API gateway",
            "session",
            "cookie",
        ],
        "actions": [
            "go to therapy",
            "stay up all night",
            "quit",
            "go broke",
            "get promoted",
            "take a vacation",
            "run away",
            "hide",
            "celebrate",
            "apologize",
            "start a band",
            "order a coffee",
            "refuse to merge",
            "bring a ladder to work",
            "go back to school",
        ],
        "reasons": [
            "too many packets",
            "a firewall around its heart",
            "a password it could not remember",
            "a handshake that never connected",
            "a router with no sense of direction",
            "a timeout it took personally",
            "a phishing email that looked sincere",
            "a VPN with trust issues",
            "a server that would not serve",
            "a DNS lookup that went nowhere",
            "a cookie it should not have accepted",
            "a session that expired too soon",
            "a port that was always closed",
            "a proxy for its real feelings",
            "a load balancer with too much on its plate",
            "a packet loss it could not recover from",
        ],
    },
    "math": {
        "tags": ["math", "science"],
        "subjects": [
            "math book",
            "equation",
            "angle",
            "zero",
            "negative number",
            "atom",
            "molecule",
            "scientist",
            "hypothesis",
            "experiment",
            "calculator",
            "graph",
            "prime number",
            "fraction",
            "variable",
        ],
        "actions": [
            "go to therapy",
            "stay up all night",
            "quit",
            "go broke",
            "get promoted",
            "take a vacation",
            "run away",
            "hide",
            "celebrate",
            "apologize",
            "start a band",
            "order a coffee",
            "refuse to merge",
            "bring a ladder to work",
            "go back to school",
        ],
        "reasons": [
            "too many problems",
            "an angle it could not face",
            "a divided heart",
            "an equation with no solution",
            "a negative attitude",
            "a half-life crisis",
            "too much pressure",
            "a reaction it could not control",
            "an atom that would not bond",
            "a hypothesis it could not prove",
            "a fraction of self-esteem",
            "a prime number with no friends",
            "a graph with no direction",
            "a variable it could not solve for",
            "a calculator with no answers",
            "an experiment that went sideways",
        ],
    },
    "school": {
        "tags": ["school", "work"],
        "subjects": [
            "student",
            "teacher",
            "homework",
            "exam",
            "group project",
            "deadline",
            "meeting",
            "coffee machine",
            "printer",
            "intern",
            "professor",
            "textbook",
            "lecture",
            "semester",
            "quiz",
        ],
        "actions": [
            "go to therapy",
            "stay up all night",
            "quit",
            "go broke",
            "get promoted",
            "take a vacation",
            "run away",
            "hide",
            "celebrate",
            "apologize",
            "start a band",
            "order a coffee",
            "refuse to merge",
            "bring a ladder to work",
            "go back to school",
        ],
        "reasons": [
            "too much homework",
            "a pop quiz it did not study for",
            "a deadline that moved closer",
            "a meeting that could have been an email",
            "too many group projects",
            "a grade it could not curve",
            "a teacher with a sense of humor",
            "a coffee machine that broke",
            "a printer that sensed fear",
            "a Monday that felt like a month",
            "a textbook with no pictures",
            "a lecture that outlived the semester",
            "a quiz with a hidden question",
            "a group project with one worker",
            "a deadline that brought friends",
            "a semester with no breaks",
        ],
    },
}


def load_curated(path: Path = JOKE_PATH) -> List[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        {
            "id": f"curated-{entry['id']}",
            "text": entry["text"],
            "tags": list(entry.get("tags", ["general"])),
            "type": entry.get("type", "one-liner"),
        }
        for entry in payload["jokes"]
    ]


def generate_template_jokes(per_category: int = 20, seed: int = 2026) -> List[dict]:
    rng = random.Random(seed)
    jokes: List[dict] = []
    for category, spec in CATEGORY_SPECS.items():
        subjects = list(spec["subjects"])
        actions = list(spec["actions"])
        reasons = list(spec["reasons"])
        combos = list(itertools.product(subjects, actions, reasons))
        rng.shuffle(combos)

        used_subjects: Dict[str, int] = {}
        used_reasons: Dict[str, int] = {}
        chosen = []
        for subject, action, reason in combos:
            if used_subjects.get(subject, 0) >= 2:
                continue
            if used_reasons.get(reason, 0) >= 2:
                continue
            text = f"Why did the {subject} {action}? Because of {reason}."
            if any(text == item["text"] for item in chosen):
                continue
            chosen.append(
                {
                    "id": f"template-{category}-{len(chosen):02d}",
                    "text": text,
                    "tags": list(spec["tags"]) + [category],
                    "type": "one-liner",
                }
            )
            used_subjects[subject] = used_subjects.get(subject, 0) + 1
            used_reasons[reason] = used_reasons.get(reason, 0) + 1
            if len(chosen) >= per_category:
                break
        jokes.extend(chosen)
    return jokes


COHERENT_ACTIONS = ["go to therapy", "quit", "take a vacation", "stay up all night"]


def generate_coherent_jokes(per_category: int = 30, seed: int = 2027) -> List[dict]:
    """Generate joke-shaped examples with a simple, repeated, grammatical form.

    The earlier template pool mixed too many long actions and categories, which
    made the tiny model produce word salad.  This pool keeps one structure:
    "Why did the <subject> <action>? Because of <reason>." and draws the reason
    from the same category as the subject.
    """
    rng = random.Random(seed)
    jokes: List[dict] = []
    for category, spec in CATEGORY_SPECS.items():
        combos = list(itertools.product(spec["subjects"], COHERENT_ACTIONS, spec["reasons"]))
        rng.shuffle(combos)
        seen_subjects: Dict[str, int] = {}
        chosen: List[dict] = []
        for subject, action, reason in combos:
            if seen_subjects.get(subject, 0) >= 2:
                continue
            text = f"Why did the {subject} {action}? Because of {reason}."
            if any(text == item["text"] for item in chosen):
                continue
            chosen.append(
                {
                    "id": f"coherent-{category}-{len(chosen):02d}",
                    "text": text,
                    "tags": list(spec["tags"]) + [category],
                    "type": "one-liner",
                }
            )
            seen_subjects[subject] = seen_subjects.get(subject, 0) + 1
            if len(chosen) >= per_category:
                break
        jokes.extend(chosen)
    return jokes


def generate_large_joke_corpus(per_category: int = 300, seed: int = 2028) -> List[dict]:
    """Generate many grammatical jokes from category-consistent slot pools."""
    rng = random.Random(seed)
    jokes: List[dict] = []
    for category, spec in CATEGORY_SPECS.items():
        combos = list(itertools.product(spec["subjects"], COHERENT_ACTIONS, spec["reasons"]))
        rng.shuffle(combos)
        chosen: List[dict] = []
        seen = set()
        for subject, action, reason in combos:
            text = f"Why did the {subject} {action}? Because of {reason}."
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            chosen.append(
                {
                    "id": f"large-{category}-{len(chosen):04d}",
                    "text": text,
                    "tags": list(spec["tags"]) + [category],
                    "type": "one-liner",
                }
            )
            if len(chosen) >= per_category:
                break
        jokes.extend(chosen)
    return jokes


def all_humor_jokes(per_category: int = 20, seed: int = 2026) -> List[dict]:
    jokes = load_curated() + generate_template_jokes(per_category, seed)
    seen = set()
    unique = []
    for joke in jokes:
        key = joke["text"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(joke)
    return unique
