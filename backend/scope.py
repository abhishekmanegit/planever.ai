from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, Set, Tuple

from backend.jokes import is_joke_request

_SCOPE_PATH = Path(__file__).resolve().parents[1] / "data" / "technical_scope.txt"

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#*_-]*")
_APOSTROPHE = re.compile(r"['\u2019]")

_SMALLTALK = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?:hi|hello|hey|hiya|yo|howdy|greetings)(?:\s+(?:there|again|bot|ai|abhiai|socketai))?",
        r"good\s+(?:morning|afternoon|evening|night)",
        r"(?:thanks?|thank\s+you|thx|ty|much\s+appreciated|appreciate\s+it)",
        r"(?:bye|goodbye|see\s+you|see\s+ya|take\s+care)",
        r"(?:ok|okay|sure|yes|yeah|yep|no|nope|great|nice|cool|awesome|got\s+it|i\s+see|sounds\s+good|alright|fine)",
        r"(?:who\s+are\s+you|what\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|what\s+can\s+you\s+do|what\s+do\s+you\s+do|help|what\s+can\s+i\s+ask|tell\s+me\s+about\s+yourself|introduce\s+yourself)",
        r"(?:how\s+are\s+you(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|sup)",
        r"(?:i(?:'m|\s+am)\s+(?:fine|good|okay|ok)|not\s+bad)",
        r"(?:are\s+you\s+(?:ok|okay|there|alive|human|a\s+robot|an\s+ai|sure))",
        r"(?:do\s+you\s+understand|can\s+you\s+hear\s+me|nice\s+to\s+meet\s+you)",
    )
)

_INFORMATION = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:what|who|whom|whose|which|when|where|why|how)\b",
        r"^\s*(?:tell|explain|define|describe|compare|list|summari[sz]e|translate|calculate|solve|teach|show|give)\b",
        r"^\s*(?:is|are|was|were|do|does|did|can|could|should|would|will|has|have|had|am)\b",
        r"\b(?:tell|explain|define|describe|compare|list|show|give)\s+(?:me|us|about)\b",
        r"\b(?:i\s+(?:want|need|would\s+like)\s+to\s+know|do\s+you\s+know|can\s+you\s+(?:tell|explain|describe|show)|could\s+you\s+(?:tell|explain|describe|show))\b",
    )
)

_CODE = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:write|create|build|implement|debug|fix|generate|refactor|optimize)\b.*"
        r"\b(?:code|program|script|function|class|method|query|regex|api|algorithm|snippet|implementation)\b",
        r"\b(?:code|program|script|function|class|method|query|regex|api|algorithm|snippet|implementation)\b.*"
        r"\b(?:write|create|build|implement|debug|fix|generate|refactor|optimize)\b",
        r"\b(?:syntax|compile|compiler|traceback|stack\s*trace|exception|runtime\s+error|segmentation\s+fault|null\s+pointer)\b",
        r"\b(?:in|using|with)\s+(?:python|java|javascript|typescript|c\+\+|c#|go|rust|sql|html|css|react|node|bash|shell|kotlin|swift|php|ruby)\b",
        r"^\s*(?:print|console\.log|def\s|class\s|function\s|select\s|insert\s|update\s|delete\s|import\s|from\s|#include|public\s|private\s|const\s|let\s|var\s)",
        r"\b(?:hello\s+world|unit\s+test|test\s+case)\b",
    )
)

_DEFINITION = re.compile(
    r"\bwhat\s+(?:is|are)\b|\bdefine\b",
    re.IGNORECASE,
)

_PERSONAL = re.compile(
    r"\b(?:"
    r"what(?:'s|\s+is)\s+my\s+(?:name|age|birthday|email|phone|address)|"
    r"who\s+am\s+i|"
    r"do\s+you\s+(?:know|remember)\s+my\s+name|"
    r"(?:do\s+you\s+)?remember\s+me|"
    r"what\s+did\s+i\s+(?:just\s+)?(?:say|ask|tell\s+you)"
    r")\b",
    re.IGNORECASE,
)

_GENERIC_PHRASES = frozenset({("difference", "between")})

_BROAD_SINGLE = frozenset(
    {
        "c",
        "go",
        "rest",
        "solid",
        "row",
        "view",
        "table",
        "join",
        "having",
        "equal",
        "model",
        "temperature",
    }
)


def _tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = _APOSTROPHE.sub("", normalized)
    return _TOKEN.findall(normalized)


def _clean_utterance(text: str) -> str:
    return " ".join(text.strip().lower().split()).strip(" ?!.,;:")


@lru_cache(maxsize=1)
def _known_phrases() -> FrozenSet[Tuple[str, ...]]:
    try:
        lines = _SCOPE_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()

    phrases: Set[Tuple[str, ...]] = set()
    for line in lines:
        tokens = tuple(_tokenize(line))
        if not tokens:
            continue
        if len(tokens) == 1 and tokens[0] in _BROAD_SINGLE:
            continue
        if tokens in _GENERIC_PHRASES:
            continue
        phrases.add(tokens)
    return frozenset(phrases)


@lru_cache(maxsize=1)
def _max_phrase_length() -> int:
    return max((len(phrase) for phrase in _known_phrases()), default=0)


def is_smalltalk(message: str) -> bool:
    text = _clean_utterance(message)
    if not text:
        return False
    return any(pattern.fullmatch(text) for pattern in _SMALLTALK)


def is_information_request(message: str) -> bool:
    text = message.strip()
    if not text:
        return False
    if text.endswith("?"):
        return True
    return any(pattern.search(text) for pattern in _INFORMATION)


def is_code_request(message: str) -> bool:
    text = message.strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _CODE)


def is_definition_request(message: str) -> bool:
    return bool(_DEFINITION.search(message))


def is_personal_question(message: str) -> bool:
    return bool(_PERSONAL.search(message))


def personal_reply(message: str) -> str:
    if re.search(r"\bname\b", message, re.IGNORECASE):
        return (
            "I don't know your name—you haven't told me, and I don't keep "
            "personal profiles. What should I call you?"
        )
    return (
        "I don't have access to your personal information or memory. "
        "You can tell me what you'd like me to know."
    )


def is_known_technical(message: str) -> bool:
    tokens = _tokenize(message)
    if not tokens:
        return False

    phrases = _known_phrases()
    max_length = min(_max_phrase_length(), len(tokens))
    for length in range(1, max_length + 1):
        for start in range(len(tokens) - length + 1):
            if tuple(tokens[start : start + length]) in phrases:
                return True
    return False


def is_out_of_scope(message: str) -> bool:
    text = message.strip()
    if not text:
        return False
    if is_joke_request(text):
        return False
    if is_smalltalk(text):
        return False
    if is_code_request(text):
        return False
    if is_known_technical(text):
        return False
    return is_information_request(text)


def refusal_message() -> str:
    return (
        "I'm sorry, but I don't have reliable information about that, and I "
        "don't want to invent an answer. I'm a small model focused on computer "
        "science. Ask me about algorithms, data structures, programming, "
        "databases, networks, or operating systems."
    )
