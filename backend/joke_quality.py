from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Optional, Set, Tuple

from backend.jokes import looks_like_joke

_WORD = re.compile(r"[a-z]+")
_STRUCTURE = re.compile(
    r"why did the (.+?) "
    r"(go to therapy|quit|take a vacation|stay up all night|go broke|"
    r"get promoted|run away|hide|celebrate|apologize)"
    r"\?\s+because(?: of)? (.+?)[.!]?$",
    re.IGNORECASE,
)

_CATEGORY_TERMS: dict[str, set[str]] = {
    "programming": {
        "programmer",
        "developer",
        "engineer",
        "code",
        "coding",
        "coder",
        "compiler",
        "function",
        "variable",
        "class",
        "algorithm",
        "merge",
        "build",
        "semicolon",
        "dependency",
        "dependencies",
        "argument",
        "arguments",
        "intern",
        "maintainer",
        "reviewer",
        "python",
        "java",
        "javascript",
        "software",
    },
    "computer": {
        "computer",
        "laptop",
        "desktop",
        "keyboard",
        "mouse",
        "monitor",
        "printer",
        "gpu",
        "cpu",
        "ram",
        "battery",
        "webcam",
        "speaker",
        "drive",
        "screen",
        "byte",
        "bytes",
        "hardware",
    },
    "database": {
        "database",
        "sql",
        "query",
        "table",
        "index",
        "key",
        "transaction",
        "dba",
        "warehouse",
        "cache",
        "row",
        "column",
        "schema",
        "commit",
        "rollback",
        "join",
        "nosql",
        "mongodb",
    },
    "bugs": {
        "bug",
        "exception",
        "trace",
        "debugger",
        "test",
        "crash",
        "warning",
        "log",
        "breakpoint",
        "assertion",
        "race",
        "condition",
        "regression",
        "stacktrace",
        "error",
    },
    "ai": {
        "ai",
        "model",
        "neural",
        "robot",
        "chatbot",
        "machine",
        "learning",
        "training",
        "dataset",
        "embedding",
        "classifier",
        "agent",
        "perceptron",
        "transformer",
        "loss",
        "gradient",
        "token",
        "prompt",
        "epoch",
        "benchmark",
        "inference",
    },
    "network": {
        "router",
        "server",
        "firewall",
        "password",
        "vpn",
        "packet",
        "dns",
        "hacker",
        "phishing",
        "proxy",
        "load",
        "balancer",
        "api",
        "gateway",
        "session",
        "cookie",
        "network",
        "cable",
        "port",
        "timeout",
        "internet",
        "wifi",
        "cloud",
    },
    "math": {
        "math",
        "equation",
        "angle",
        "zero",
        "number",
        "atom",
        "molecule",
        "graph",
        "geometry",
        "algebra",
        "calculus",
        "derivative",
        "gradient",
        "probability",
        "statistics",
        "fraction",
        "prime",
    },
    "school": {
        "school",
        "teacher",
        "student",
        "exam",
        "homework",
        "semester",
        "grade",
        "class",
        "textbook",
        "quiz",
        "deadline",
        "project",
        "lecture",
        "campus",
        "study",
    },
    "coffee": {
        "coffee",
        "espresso",
        "latte",
        "mug",
        "barista",
        "caffeine",
        "brew",
        "cup",
        "machine",
    },
    "work": {
        "office",
        "job",
        "meeting",
        "team",
        "manager",
        "boss",
        "deadline",
        "email",
        "project",
        "promotion",
        "overtime",
        "coworker",
    },
}

_ALL_TERMS = {term for terms in _CATEGORY_TERMS.values() for term in terms}
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "at", "for",
    "with", "from", "by", "as", "is", "are", "was", "were", "be", "been", "it",
    "its", "this", "that", "these", "those", "i", "you", "he", "she", "we",
    "they", "me", "my", "your", "our", "their", "his", "her", "them", "us",
    "who", "what", "why", "how", "when", "where", "which", "do", "does", "did",
    "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "not", "no", "yes", "so", "very", "just", "too", "also", "than", "more",
    "most", "some", "any", "all", "one", "two", "three", "few", "many", "much",
    "about", "into", "over", "under", "again", "another", "there", "here",
}


@lru_cache(maxsize=1)
def _common_words() -> frozenset[str]:
    path = Path(__file__).resolve().parents[1] / "data" / "joke_wordlist.txt"
    try:
        return frozenset(
            word.strip()
            for word in path.read_text(encoding="utf-8").splitlines()
            if word.strip()
        )
    except OSError:
        return frozenset()


def normalize_text(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _extract(text: str) -> Tuple[Optional[str], Optional[str]]:
    match = _STRUCTURE.search(text.strip())
    if match is None:
        return None, None
    return match.group(1).strip(), match.group(3).strip()


def _categories(text: str) -> set[str]:
    words = set(_tokens(text))
    return {
        category
        for category, terms in _CATEGORY_TERMS.items()
        if words & terms
    }


def joke_quality_score(text: str, topic_terms: Optional[Set[str]] = None) -> float:
    value = text.strip()
    if not value:
        return -99.0

    score = 0.0
    if looks_like_joke(value):
        score += 1.0

    words = _tokens(value)
    if 8 <= len(words) <= 32:
        score += 1.0
    elif len(words) > 40:
        score -= 2.0

    if topic_terms:
        if any(term in value.lower() for term in topic_terms):
            score += 3.0
        else:
            score -= 2.0

    subject, reason = _extract(value)
    if subject and reason:
        score += 3.0
        subject_categories = _categories(subject)
        reason_categories = _categories(reason)
        if subject_categories and reason_categories:
            score += 2.0 if subject_categories & reason_categories else -2.0
        subject_words = set(_tokens(subject)) - _STOPWORDS
        reason_words = set(_tokens(reason))
        if subject_words & reason_words:
            score -= 2.0
        if len(_tokens(reason)) < 2:
            score -= 1.0

    common = _common_words()
    if common:
        unknown = [
            word
            for word in words
            if len(word) >= 2 and word not in common and word not in _ALL_TERMS
        ]
        score -= min(len(unknown), 3) * 2.5

    return score


def is_duplicate(text: str, other: str, threshold: float = 0.88) -> bool:
    first = normalize_text(text)
    second = normalize_text(other)
    if not first or not second:
        return False
    if first == second:
        return True
    return SequenceMatcher(None, first, second).ratio() >= threshold
