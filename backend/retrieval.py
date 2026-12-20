from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from backend.answer_style import strip_source_markers
from backend.scope import is_definition_request
from backend.websearch import SearchResponse, SearchResult, SearchService

_WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)?", re.UNICODE)
_FRESH = re.compile(
    r"\b(?:current|currently|latest|today|tonight|now|recent|"
    r"news|price|stock|weather|election|elected|incumbent|"
    r"mla|mp|ceo|president|prime\s+minister|chief\s+minister)\b",
    re.IGNORECASE,
)
_FACT = re.compile(r"^([A-Za-z][A-Za-z0-9 _-]{0,40}):\s*(.+)$")
_BAD_DEFINITION_FACTS = frozenset(
    {
        "anthem",
        "author",
        "caption",
        "developer",
        "flag",
        "image",
        "latest release version",
        "license",
        "logo",
        "map",
        "motto",
        "programming language",
        "quote",
        "released",
        "screenshot",
        "sign",
        "text",
        "title",
        "website",
    }
)

_MARKETING = re.compile(
    r"\b(?:everywhere|download|hosting|buy|shop|pricing|subscribe|"
    r"start\s+exploring|packages\s+for|sign\s+up|contact\s+sales|"
    r"free\s+trial|cookies?)\b",
    re.IGNORECASE,
)

_BAD_SNIPPETS = (
    "may refer to",
    "disambiguation",
    "coordinates",
    "wikitable",
    "category:",
    "logo",
    "party logo",
    "current role:",
    "headline:",
    "this article is about",
    "for other uses",
    "↑",
    "could not find",
    "filter by",
    "accessibility",
    "current year text",
    "members of legislative assembly",
    "states showing",
    "pushpin",
    '")',
    "explore:",
    "who's who",
    "his excellency",
    "diplomatic",
)

_ALIASES = {
    "aamdar": "MLA",
    "amdar": "MLA",
    "आमदार": "MLA",
    "विधानसभा": "assembly constituency",
    "inida": "India",
    "indai": "India",
    "pm": "prime minister",
    "cm": "chief minister",
    "ceo": "CEO",
}

_AMBIGUOUS_PROGRAMMING = {
    "c",
    "c#",
    "c++",
    "dart",
    "go",
    "java",
    "kotlin",
    "perl",
    "python",
    "ruby",
    "rust",
    "swift",
    "typescript",
}

_BLOCKED_DOMAINS = (
    "answers.com",
    "brainly.",
    "chegg.com",
    "coursehero.com",
    "facebook.com",
    "instagram.com",
    "pinterest.",
    "quora.com",
    "reddit.com",
    "scribd.com",
    "slideshare.net",
    "studocu.com",
    "thefreedictionary.com",
    "tiktok.com",
    "twitter.com",
    "yourdictionary.com",
    "x.com",
    "youtu.be",
    "youtube.com",
)

_STOPWORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "brief",
    "briefly",
    "by",
    "can",
    "concise",
    "could",
    "define",
    "describe",
    "definition",
    "did",
    "do",
    "does",
    "explain",
    "for",
    "from",
    "give",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "meaning",
    "my",
    "of",
    "on",
    "or",
    "please",
    "show",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "to",
    "us",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whom",
    "whose",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}

_FRESH_WORDS = {
    "current",
    "currently",
    "latest",
    "now",
    "recent",
    "today",
    "tonight",
}

_YEAR = re.compile(r"^(?:19|20)\d{2}$")

_KEEP_SHORT = {"c", "r", "go"}

_TITLE_PENALTIES = {
    "deputy": -8.0,
    "list": -6.0,
    "office": -5.0,
    "history": -2.0,
    "spouse": -8.0,
    "election": -1.0,
    "results": -2.0,
    "municipal": -2.0,
    "corporation": -2.0,
}


@dataclass(frozen=True)
class RetrievalAnswer:
    answer: str
    sources: List[Dict[str, str]]
    provider: str
    query: str
    score: float = 0.0


class RetrievalService:
    def __init__(self, search_service: Optional[SearchService] = None) -> None:
        self.search_service = search_service or SearchService()

    @property
    def enabled(self) -> bool:
        return self.search_service.enabled

    @property
    def provider_names(self) -> Tuple[str, ...]:
        return self.search_service.provider_names

    def answer(self, message: str, max_results: int = 5) -> Optional[RetrievalAnswer]:
        if not self.enabled:
            return None
        queries = build_search_queries(message)
        if not queries:
            return None
        definition = is_definition_request(message)
        best: Optional[RetrievalAnswer] = None
        attempts = 2 if definition else 1
        for query in queries[:attempts]:
            if definition:
                response = self.search_service.search_all(query, max_results)
            else:
                response = self.search_service.search(query, max_results)
            if not response.results:
                continue
            answer = _build_answer(message, response)
            if answer is None:
                continue
            if not definition:
                return answer
            if best is None or answer.score > best.score:
                best = answer
            if best.score >= 11.5:
                break
        return best


def needs_fresh_search(message: str) -> bool:
    return bool(_FRESH.search(message)) or any(
        _YEAR.fullmatch(token) for token in _WORD.findall(message)
    )


def build_search_queries(message: str) -> List[str]:
    text = " ".join(message.strip().split())
    if not text:
        return []
    aliased = _apply_aliases(text)
    tokens = [_normalize_token(token) for token in _WORD.findall(aliased)]
    keywords = [
        token
        for token in tokens
        if token
        and token not in _STOPWORDS
        and (len(token) > 1 or token in _KEEP_SHORT)
    ]
    if not keywords:
        keywords = tokens
    if not keywords:
        return []

    compact = " ".join(keywords)
    reversed_query = " ".join(reversed(keywords))
    without_fresh = [
        token
        for token in keywords
        if token not in _FRESH_WORDS and not _YEAR.fullmatch(token)
    ]
    variants = [compact, reversed_query]
    if without_fresh and without_fresh != keywords:
        variants.append(" ".join(without_fresh))
    variants.append(aliased)
    if "version" in keywords and {"latest", "current"} & set(keywords):
        entity = " ".join(
            token for token in keywords if token not in {"latest", "current", "version"}
        )
        if entity:
            variants.insert(0, f"{entity} latest release version")
            variants.insert(1, f"{entity} version history")
    if is_definition_request(text) and len(keywords) == 1:
        entity = keywords[0]
        if entity in _AMBIGUOUS_PROGRAMMING:
            variants.insert(0, f"{entity} programming language")
    return _dedupe(variants)



def _skip_result(
    result: SearchResult,
    terms: Set[str],
    question: str,
) -> bool:
    url = result.url.lower()
    if any(domain in url for domain in _BLOCKED_DOMAINS):
        return True
    title = result.title.lower()
    question_lower = question.lower()
    if "deputy" not in terms and re.search(r"\bdeputy\b", title):
        return True
    if "spouse" not in terms and re.search(r"\bspouse\b", title):
        return True
    if (
        "office" not in terms
        and re.search(r"\boffice\b", title)
        and re.search(r"\b(?:who|whom|whose)\b", question_lower)
    ):
        return True
    return False

def _build_answer(
    message: str,
    response: SearchResponse,
) -> Optional[RetrievalAnswer]:
    terms = _query_terms(message) | _query_terms(response.query)
    candidates: List[Tuple[float, str, SearchResult]] = []
    for result in response.results:
        if _skip_result(result, terms, message):
            continue
        for snippet in _split_snippets(result.content):
            if is_definition_request(message):
                if _MARKETING.search(snippet.lower()):
                    continue
                fact = _FACT.match(snippet)
                if fact and fact.group(1).strip().lower() in _BAD_DEFINITION_FACTS:
                    continue
            score = _score_snippet(snippet, result, terms, message)
            if score >= 4.5:
                candidates.append((score, snippet, result))
    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    single_fact = is_definition_request(message) or bool(
        re.search(r"\b(?:latest|current)\b", message, re.IGNORECASE)
        and re.search(r"\bversion\b", message, re.IGNORECASE)
    )
    limit = 1 if single_fact else 3
    selected: List[Tuple[str, SearchResult]] = []
    per_result: Dict[str, int] = {}
    seen: Set[str] = set()
    for _score, snippet, result in candidates:
        normalized = _normalize_text(snippet)
        if not normalized or normalized in seen:
            continue
        if per_result.get(result.url, 0) >= 2:
            continue
        seen.add(normalized)
        per_result[result.url] = per_result.get(result.url, 0) + 1
        selected.append((snippet, result))
        if len(selected) >= limit:
            break
    if not selected:
        return None

    sources: List[Dict[str, str]] = []
    seen_urls: Set[str] = set()
    for _snippet, result in selected:
        if result.url in seen_urls:
            continue
        seen_urls.add(result.url)
        sources.append(
            {
                "title": result.title or result.url,
                "url": result.url,
                "provider": response.provider,
            }
        )

    if len(selected) == 1:
        answer = _present(selected[0][0])
    else:
        answer = "\n".join(f"- {_present(snippet)}" for snippet, _ in selected)

    return RetrievalAnswer(
        answer=answer,
        sources=sources,
        provider=response.provider,
        query=response.query,
        score=candidates[0][0],
    )


def _apply_aliases(text: str) -> str:
    output = text
    for source, target in _ALIASES.items():
        output = re.sub(
            rf"(?<!\w){re.escape(source)}(?!\w)",
            target,
            output,
            flags=re.IGNORECASE,
        )
    return output


def _query_terms(text: str) -> Set[str]:
    aliased = _apply_aliases(text)
    return {
        token
        for token in (_normalize_token(item) for item in _WORD.findall(aliased))
        if token
        and token not in _STOPWORDS
        and (len(token) > 1 or token in _KEEP_SHORT)
    }


def _split_snippets(content: str) -> List[str]:
    snippets: List[str] = []
    seen: Set[str] = set()
    for block in re.split(r"\n\s*\n", content):
        block = block.strip()
        if not block:
            continue
        if block.lower().startswith("infobox facts:"):
            block = block.split(":", 1)[1].strip()
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("|") and line.endswith("|"):
                inner = line.strip("|").strip()
                if inner.count("|") > 1:
                    continue
                line = inner
            elif " | " in line:
                line = line.split(" | ", 1)[0].strip()
            for part in re.split(r"(?<=[.!?])\s+", line):
                snippet = " ".join(part.split()).strip(" •\t")
                if len(snippet) < 8 or len(snippet) > 500:
                    continue
                if (
                    snippet.endswith(("...", "…"))
                    or snippet.startswith("#")
                    or snippet.startswith("[...]")
                ):
                    continue
                lowered = snippet.lower()
                if any(marker in lowered for marker in _BAD_SNIPPETS):
                    continue
                if lowered.startswith(("incumbent: vacant", "incumbent vacant")):
                    continue
                if lowered.startswith(
                    ("see also", "references", "external links", "further reading")
                ):
                    continue
                words = snippet.split()
                if (
                    len(words) <= 5
                    and ":" not in snippet
                    and not re.search(r"\d", snippet)
                    and not re.search(
                        r"\b(?:incumbent|winner|party|mla|mp|ceo|president|"
                        r"minister|capital|located|is|was)\b",
                        lowered,
                    )
                ):
                    continue
                normalized = _normalize_text(snippet)
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                snippets.append(snippet)
    return snippets


def _definition_boost(snippet: str, terms: Set[str]) -> float:
    lowered = snippet.lower()
    verb = re.search(
        r"\b(?:is|are|refers?\s+to|means|describes?|denotes?)\b",
        lowered,
    )
    if verb is None:
        return 0.0
    prefix = lowered[: verb.start()]
    best = 0.0
    for term in terms:
        match = re.search(
            rf"(?<![\w-]){re.escape(term)}(?![\w-])(?!-)",
            prefix,
        )
        if match is None:
            continue
        after = re.sub(r"\([^)]*\)", "", prefix[match.end() :])
        after = re.sub(r"[^\w]+", " ", after).strip()
        if after:
            continue
        before = prefix[: match.start()]
        before_tokens = re.findall(r"[a-z0-9]+", before)
        if before_tokens and before_tokens[0] in {
            "after",
            "although",
            "because",
            "before",
            "during",
            "if",
            "since",
            "though",
            "unless",
            "when",
            "while",
        }:
            continue
        in_parentheses = bool(
            re.search(rf"\([^)]*{re.escape(term)}[^)]*\)", prefix)
        )
        if (
            not in_parentheses
            and before_tokens
            and before_tokens[-1] not in {"a", "an", "the"}
        ):
            if len(before_tokens) <= 2:
                best = max(best, 1.5)
            continue
        before_words = len(before_tokens)
        if before_words <= 1:
            best = max(best, 4.5)
        elif before_words <= 3:
            best = max(best, 3.5)
        elif before_words <= 6:
            best = max(best, 3.5)
        if in_parentheses:
            best = max(best, 3.5)
    predicate = lowered[verb.end() :].lstrip()
    if best and re.match(r"(?:a|an|the)\s+\w", predicate):
        best += 1.5
    return best


def _score_snippet(
    snippet: str,
    result: SearchResult,
    terms: Set[str],
    question: str,
) -> float:
    lowered = snippet.lower()
    title_lower = result.title.lower()
    question_lower = question.lower()
    present_question = bool(
        re.search(r"\b(?:who\s+is|what\s+is|current|latest|now)\b", question_lower)
    )
    score = result.score * 2.0 + _domain_boost(result.url)
    matched: Set[str] = set()
    for term in terms:
        if term in lowered and term not in matched:
            score += 2.0
            matched.add(term)
        if term in title_lower:
            score += 1.5

    if _FACT.match(snippet):
        score += 1.0
    if re.search(
        r"\b(?:is|was|are|were|elected|serves|served|became|born|"
        r"holds|representing|incumbent|party|winner|capital|located)\b",
        lowered,
    ):
        score += 0.75

    if re.search(r"\b(?:incumbent|sitting)\b", lowered):
        score += 2.5
    elif re.search(r"\bcurrent(?:ly)?\b", lowered):
        score += 0.5
    if present_question and re.search(r"\bsince\b", lowered):
        if re.search(r"\b(?:19|20)\d{2}\b", snippet):
            score += 1.5
    if present_question and re.search(r"\bwas\b", lowered):
        if not re.search(r"\b(?:is|are|since)\b", lowered):
            score -= 1.5
    if present_question and re.search(
        r"\b(?:first|former|longest|only|died|history)\b", lowered
    ):
        score -= 1.0
    if title_lower.startswith("list of") and not re.search(
        r"\blist\b", question_lower
    ):
        score -= 4.0
    if _normalize_text(snippet) == _normalize_text(result.title):
        score -= 3.0
    for word, penalty in _TITLE_PENALTIES.items():
        if re.search(rf"\b{re.escape(word)}\b", title_lower):
            score += penalty
    if is_definition_request(question):
        score += _definition_boost(snippet, terms)
        if _normalize_text(result.title) in terms:
            score += 5.0
        if _MARKETING.search(lowered):
            score -= 6.0
    if "mla" in terms:
        if re.search(r"\b(?:constituency|assembly)\b", title_lower):
            score += 3.0
        elif "mla" not in title_lower:
            score -= 2.0
    if "office" not in terms and re.search(r"\boffice\b", title_lower):
        score -= 5.0
    if re.search(r"\bmunicipal corporation\b", lowered):
        score -= 2.5
    if re.match(r"top\s+(?:left|right|centre|center)|bottom\s+", lowered):
        score -= 2.0
    if snippet.count("|") >= 2 or snippet.startswith("|") or snippet.endswith("|"):
        score -= 1.5

    if re.search(r"\b(?:who|whom|whose)\b", question_lower):
        if re.search(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}", snippet):
            score += 1.5
        fact = _FACT.match(snippet)
        if fact:
            label = fact.group(1).strip().lower()
            if label in {
                "ceo",
                "incumbent",
                "minister",
                "mla",
                "mp",
                "name",
                "president",
                "prime minister",
            }:
                score += 5.0
        elif re.search(r"\b(?:incumbent|current|sitting)\b", lowered):
            if re.search(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}", snippet):
                score += 3.0
        if re.search(
            r"\b(?:ranks?|order of precedence|appointed by|"
            r"confidence of the majority|responsible to|consists of|"
            r"is headed by)\b",
            lowered,
        ):
            score -= 4.0
        if (
            len(snippet.split()) <= 5
            and ":" not in snippet
            and not re.search(r"\d", snippet)
            and not re.search(
                r"\b(?:incumbent|current|sitting|elected|winner)\b", lowered
            )
        ):
            score -= 6.0
    if re.search(r"\bwhen\b", question_lower):
        if re.search(r"\b(?:19|20)\d{2}\b", snippet):
            score += 2.0
    if re.search(r"\bhow\s+many\b", question_lower):
        if re.search(r"\d", snippet):
            score += 1.5
    if re.search(r"\blatest\b", question_lower):
        if re.search(
            r"\b(?:latest|current)\s+(?:stable\s+)?(?:release|version)\b",
            lowered,
        ):
            score += 2.0
        if re.search(r"\blatest\s+stable\s+(?:release|version)\b", lowered):
            score += 3.0
        if re.search(r"\b\d+\.\d+(?:\.\d+)?\b", snippet):
            score += 1.0
        if re.search(
            r"\b(?:preview|beta|alpha|release\s+candidate|rc)\b", lowered
        ) and not re.search(r"\b(?:preview|beta|alpha|release\s+candidate|rc)\b", question_lower):
            score -= 2.5
        years = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b", snippet)]
        if years and max(years) < date.today().year - 1:
            score -= 4.0
    if len(snippet) > 320:
        score -= 1.0
    return score


def _domain_boost(url: str) -> float:
    lowered = url.lower()
    if any(
        domain in lowered
        for domain in (".gov", ".gov.in", ".nic.in", "pmindia.gov.in")
    ):
        return 2.0
    if "wikipedia.org" in lowered:
        return 0.5
    if "linkedin.com" in lowered:
        return -2.0
    if any(domain in lowered for domain in ("brainly.", "quora.com", "answers.com")):
        return -2.5
    return 0.0


def _present(snippet: str) -> str:
    text = " ".join(strip_source_markers(snippet).split()).strip()
    fact = _FACT.match(text)
    if fact and len(text.split()) <= 24:
        label = fact.group(1).strip()
        label = _FACT_LABELS.get(label.lower(), label)
        text = f"{label}: {fact.group(2).strip()}"
    elif text.lower().startswith("incumbent "):
        text = "Incumbent: " + text[len("incumbent ") :]
    else:
        text = text[:320].rsplit(" ", 1)[0] + "…" if len(text) > 320 else text
        if text:
            text = text[0].upper() + text[1:]
    if text.endswith(":"):
        text = text[:-1] + "."
    elif text and text[-1] not in ".?!":
        text += "."
    return text


_FACT_LABELS = {
    "constituency no": "Constituency number",
    "incumbent since": "In office since",
    "mla": "MLA",
    "mp": "MP",
    "ceo": "CEO",
}


def _normalize_token(token: str) -> str:
    normalized = unicodedata.normalize("NFKC", token).lower()
    return normalized.replace("\u2019", "'")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _dedupe(values: Iterable[str]) -> List[str]:
    output: List[str] = []
    seen: Set[str] = set()
    for value in values:
        key = value.strip()
        if not key or key.lower() in seen:
            continue
        seen.add(key.lower())
        output.append(key)
    return output
