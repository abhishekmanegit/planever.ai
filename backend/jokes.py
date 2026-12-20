from __future__ import annotations

import json
import random
import re
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


_JOKE_PATH = Path(__file__).resolve().parents[1] / "data" / "jokes.json"

_JOKE_WORDS = re.compile(r"\b(?:jokes?|funny|laugh)\b|\bhumou?r me\b")
_JOKE_EXCLUDE = re.compile(
    r"\b(?:explain|analy[sz]e|meaning of|definition of|"
    r"what makes .* funny|why (?:is|are) .* funny|"
    r"is this a joke|are you joking|you(?:'re| are) joking|not funny)\b"
)

_EXPLICIT_TOPIC = re.compile(
    r"\b(?:jokes?|funny|something funny)\s+(?:about|on|for|involving)\s+(.+)$",
    re.IGNORECASE,
)
_ABOUT_TOPIC = re.compile(r"\babout\s+(.+)$", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9][a-z0-9+#.]*")

_TOPIC_ALIASES = {
    "python": {"python"},
    "java": {"java"},
    "javascript": {"javascript", "js", "node", "nodejs", "react"},
    "database": {
        "database",
        "databases",
        "sql",
        "query",
        "queries",
        "db",
        "nosql",
        "mongodb",
    },
    "recursion": {"recursion", "recursive"},
    "bugs": {"bug", "bugs", "debug", "debugging", "error", "errors", "exception", "exceptions"},
    "ai": {"ai", "robot", "robots", "machine", "ml", "neural", "model", "models"},
    "network": {
        "network",
        "networking",
        "internet",
        "wifi",
        "router",
        "server",
        "servers",
        "cloud",
        "udp",
    },
    "security": {"security", "password", "passwords", "hacker", "hacking", "firewall"},
    "math": {"math", "maths", "mathematics", "algebra", "geometry"},
    "science": {"science", "physics", "chemistry", "biology"},
    "school": {
        "school",
        "college",
        "student",
        "students",
        "teacher",
        "homework",
        "study",
        "exam",
        "exams",
    },
    "coffee": {"coffee", "espresso", "latte", "mug"},
    "work": {"work", "office", "job", "meeting", "meetings", "team"},
    "programming": {
        "programming",
        "programmer",
        "programmers",
        "code",
        "coding",
        "coder",
        "developer",
        "developers",
        "software",
        "dev",
        "stack",
        "queue",
        "array",
        "tree",
        "graph",
        "algorithm",
        "algorithms",
        "variable",
        "function",
        "functions",
        "compiler",
        "api",
        "git",
        "merge",
        "binary",
    },
    "computer": {
        "computer",
        "computers",
        "pc",
        "pcs",
        "laptop",
        "laptops",
        "hardware",
        "keyboard",
        "mouse",
        "screen",
        "screens",
        "byte",
        "bytes",
        "gpu",
        "ram",
        "disk",
    },
    "knock-knock": {"knock"},
}


@dataclass(frozen=True)
class Joke:
    id: str
    text: str
    tags: tuple[str, ...]
    type: str


def is_joke_request(message: str) -> bool:
    text = message.lower().strip()
    if not _JOKE_WORDS.search(text):
        return False
    return not _JOKE_EXCLUDE.search(text)


def looks_like_joke(text: str) -> bool:
    """Cheap sanity check for generated jokes before falling back to the bank."""
    value = text.strip()
    if len(value) < 12 or len(value) > 320:
        return False
    lowered = value.lower()
    if not any(marker in lowered for marker in ("?", "because", "knock knock")):
        return False
    words = _WORD.findall(lowered)
    if len(words) < 6:
        return False
    if len(set(words)) / len(words) < 0.6:
        return False
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    if len(trigrams) != len(set(trigrams)):
        return False
    return True


_NEGATIVE_STRONG = re.compile(
    r"\b(?:not funny|isn'?t funny|wasn'?t funny|was not funny|didn'?t laugh|"
    r"i said (?:not funny|it'?s not funny)|bad joke|terrible joke|awful joke|"
    r"lame joke|that joke (?:was|is) (?:bad|terrible|awful|lame|boring|weak)|"
    r"stop (?:the )?jokes?|no more jokes?)\b"
)
_NEGATIVE_WEAK = re.compile(
    r"\b(?:meh|boo|boring|lame|cringe|weak|not great|"
    r"that'?s bad|that was bad|try again|another one)\b"
)
_REPEAT_REQUEST = re.compile(
    r"\b(?:don'?t|do not|stop) repeat(?:ing)?\b|"
    r"\b(?:same|that) joke again\b|"
    r"\byou (?:already|just) (?:said|told|gave)\b|"
    r"\bnot again\b|\bi said (?:don'?t|do not) repeat\b"
)
_POSITIVE_FEEDBACK = re.compile(
    r"\b(?:haha+|lol|lmao|rofl|that'?s funny|that was funny|"
    r"good one|nice one|love it|i liked that|made me laugh|"
    r"not bad|hysterical)\b"
)
_PLURAL_JOKE = re.compile(
    r"\bjokes\b|\b(?:some|a few|two|three|several|more)\b.*"
    r"\b(?:jokes?|funny|laugh)\b"
)


def is_negative_joke_feedback(message: str, was_joke: bool = False) -> bool:
    text = message.lower().strip()
    if _NEGATIVE_STRONG.search(text):
        return True
    return bool(was_joke and _NEGATIVE_WEAK.search(text))


def is_repeat_request(message: str) -> bool:
    return bool(_REPEAT_REQUEST.search(message.lower()))


def is_positive_joke_feedback(message: str) -> bool:
    return bool(_POSITIVE_FEEDBACK.search(message.lower()))


def is_plural_joke_request(message: str) -> bool:
    if not is_joke_request(message):
        return False
    return bool(_PLURAL_JOKE.search(message.lower()))


def joke_topic_terms(message: str) -> set[str]:
    """Return words that a generated joke should mention for an explicit topic."""
    explicit = _explicit_topic(message)
    if explicit is None:
        return set()
    topics = _canonical_topics(explicit)
    terms: set[str] = set()
    for topic in topics:
        terms.update(_TOPIC_ALIASES.get(topic, set()))
    return terms or {explicit}


def _clean_topic(raw: str) -> str:
    topic = raw.strip().strip("?.!,;:").lower()
    topic = re.sub(r"\s+", " ", topic)
    topic = re.sub(r"^(?:a|an|the|my|your|our|their|his|her)\s+", "", topic)
    topic = re.sub(r"\s+(?:please|now|today|for me)$", "", topic)
    return topic[:40].strip()


def _explicit_topic(message: str) -> Optional[str]:
    match = _EXPLICIT_TOPIC.search(message)
    if match is None:
        match = _ABOUT_TOPIC.search(message)
    if match is None:
        return None
    topic = _clean_topic(match.group(1))
    return topic or None


def _canonical_topics(text: str) -> list[str]:
    normalized = text.lower().replace("wi-fi", "wifi")
    words = set(_WORD.findall(normalized))
    return [
        topic
        for topic, aliases in _TOPIC_ALIASES.items()
        if words.intersection(aliases)
    ]


class JokeBank:
    def __init__(
        self,
        path: Optional[str | Path] = None,
        recent_limit: int = 12,
        seed: Optional[int] = None,
    ) -> None:
        joke_path = Path(path).expanduser() if path else _JOKE_PATH
        payload = json.loads(joke_path.read_text(encoding="utf-8"))
        entries = payload.get("jokes", [])
        if not entries:
            raise ValueError(f"No jokes found in {joke_path}")

        self.jokes = [
            Joke(
                id=str(entry["id"]),
                text=str(entry["text"]),
                tags=tuple(str(tag) for tag in entry.get("tags", [])),
                type=str(entry.get("type", "one-liner")),
            )
            for entry in entries
        ]
        self._by_tag: dict[str, list[Joke]] = {}
        for joke in self.jokes:
            for tag in joke.tags:
                self._by_tag.setdefault(tag, []).append(joke)
        self._general = self._by_tag.get("general", self.jokes)

        self._rng = random.Random(seed)
        self._recent: deque[str] = deque(maxlen=recent_limit)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.jokes)

    def tell(self, message: str) -> Optional[Joke]:
        if not is_joke_request(message):
            return None

        explicit = _explicit_topic(message)
        topics = _canonical_topics(explicit or message)
        topic = topics[0] if topics else None

        if topic is not None and topic in self._by_tag:
            candidates = self._by_tag[topic]
            matched = True
        elif explicit is not None:
            candidates = self._general
            matched = False
        else:
            candidates = self.jokes
            matched = True

        with self._lock:
            available = [joke for joke in candidates if joke.id not in self._recent]
            if not available:
                available = candidates
            joke = self._rng.choice(available)
            self._recent.append(joke.id)

        text = joke.text
        if explicit is not None and not matched:
            text = (
                f"I don't have a joke about {explicit} yet. "
                f"Here's a general one:\n\n{text}"
            )
        return Joke(id=joke.id, text=text, tags=joke.tags, type=joke.type)
