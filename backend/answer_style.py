from __future__ import annotations

import re

from backend.replies import topic_entity

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_CITATION = re.compile(r"\s*\[(?:[0-9][0-9,\s-]*)\]")
_SOURCE_HEADER = re.compile(r"^\s*(?:sources?|references?)\s*:.*$", re.IGNORECASE)
_URL_LINE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
_TOPIC_PREFIX = re.compile(
    r"^(?:give\s+(?:an?\s+)?examples?\s+of|advantages?\s+of|benefits?\s+of|"
    r"disadvantages?\s+of|drawbacks?\s+of|where\s+is|how\s+does)\s+",
    re.IGNORECASE,
)
_WEAK_TOPICS = {"", "it", "this", "that", "it is", "this topic", "this is"}


def _topic(question: str) -> str:
    text = _TOPIC_PREFIX.sub("", question.strip())
    return topic_entity(text) or "this topic"


def _clean_bullet(line: str) -> str:
    text = _BULLET.sub("", line.strip())
    text = re.sub(r"^#{1,6}\s*", "", text)
    text = re.sub(r"\[\.\.\.\]|\[[^\]]{0,20}\]", "", text)
    text = " ".join(text.split())
    if len(text) > 180:
        text = text[:177].rstrip() + "..."
    return text.strip(" -•")


def _intro(question: str, topic: str, followup: bool) -> str:
    topic = topic.strip() or "this topic"
    if topic.lower() in _WEAK_TOPICS:
        topic = "this topic"
    text = question.lower()
    if "example" in text or "sample" in text:
        return f"Examples involving {topic}:"
    if "why" in text or "reason" in text:
        return f"Why {topic} is used:"
    if "where" in text or "when" in text:
        return f"Where {topic} is used:"
    if "how" in text:
        return f"How {topic} is used:"
    if followup:
        return f"More about {topic}:"
    return f"For {topic}, the main points are:"


def strip_source_markers(text: str) -> str:
    kept: list[str] = []
    in_sources = False
    for line in text.splitlines():
        if _SOURCE_HEADER.match(line):
            in_sources = True
            continue
        if in_sources:
            stripped = line.strip()
            if not stripped:
                in_sources = False
                continue
            if (
                _URL_LINE.search(stripped)
                or _BULLET.match(stripped)
                or stripped.startswith(("http://", "https://", "www."))
            ):
                continue
            in_sources = False
        if not (
            _URL_LINE.search(line)
            and (
                _BULLET.match(line)
                or line.strip().startswith(("http://", "https://", "www."))
            )
        ):
            kept.append(line)
    cleaned = "\n".join(kept)
    cleaned = _CITATION.sub("", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def format_search_answer(
    question: str,
    answer: str,
    topic: str = "",
    followup: bool = False,
) -> str:
    text = strip_source_markers(answer)
    if not text:
        return text

    resolved_topic = topic.strip() or _topic(question)
    bullets = [
        _clean_bullet(line)
        for line in text.splitlines()
        if _BULLET.match(line) and _clean_bullet(line)
    ]

    if not followup and len(bullets) < 2:
        return text

    lines = [_intro(question, resolved_topic, followup)]
    if bullets:
        lines.extend(f"- {bullet}" for bullet in bullets[:2])
    else:
        lines.append(" ".join(text.split()))
    return "\n".join(lines)
