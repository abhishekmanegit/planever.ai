from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote

import httpx

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
TAVILY_API = "https://api.tavily.com/search"
USER_AGENT = (
    "AbhiAI/0.1 (local educational chatbot; "
    f"{os.environ.get('ABHIAI_CONTACT', 'https://localhost/abhiai')})"
)

_TAG = re.compile(r"<[^>]+>")
_REF = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_FILE = re.compile(r"\[\[(?:File|Image|Category):[^\]]*\]\]", re.IGNORECASE)
_TEMPLATE_LINK = re.compile(
    r"\{\{(?:party index link|party link|nowrap|small|plainlist)\|([^{}|]+)\}\}",
    re.IGNORECASE,
)
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_LINK = re.compile(r"\[\[([^|\]]+)(?:\|([^\]]+))?\]\]")
_EXTERNAL_LINK = re.compile(r"\[https?://[^\s\]]+(?:\s+([^\]]+))?\]")
_APOSTROPHES = re.compile(r"'{2,}")
_FACT_LINE = re.compile(r"^\|\s*([^=|]+?)\s*=\s*(.*)$")

_SKIP_FACT_KEYS = frozenset(
    {
        "abbreviation",
        "alt",
        "appointer",
        "appointer qualified",
        "body",
        "caption",
        "constituting instrument",
        "coordinates",
        "department",
        "deputy",
        "flag",
        "flag_alt",
        "flag border",
        "flag caption",
        "flag size",
        "footnotes",
        "image",
        "image_alt",
        "image_caption",
        "image_size",
        "insignia",
        "insignia caption",
        "insignia size",
        "logo",
        "map",
        "map_alt",
        "map_caption",
        "map_image",
        "mapsize",
        "member of",
        "name",
        "native_name",
        "native_name_lang",
        "nominator",
        "perrow",
        "post",
        "precursor",
        "residence",
        "rowspan",
        "seat",
        "style",
        "successor",
        "term length",
        "total width",
        "type",
        "website",
    }
)

_FACT_LABELS = {
    "ceo": "CEO",
    "constituency_no": "Constituency number",
    "incumbent": "Incumbent",
    "incumbent_since": "In office since",
    "mla": "MLA",
    "mp": "MP",
    "party": "Party",
}


class SearchError(RuntimeError):
    pass


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    content: str
    score: float = 0.0


@dataclass(frozen=True)
class SearchResponse:
    results: Tuple[SearchResult, ...]
    query: str
    provider: str


class WikipediaSearchProvider:
    name = "wikipedia"

    def __init__(self, timeout: float = 8.0) -> None:
        self.timeout = timeout

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        effective_query = query
        titles = self._search_titles(effective_query, max_results)
        if not titles:
            suggestion = self._suggestion(effective_query, max_results)
            if suggestion and suggestion.lower() != effective_query.lower():
                effective_query = suggestion
                titles = self._search_titles(effective_query, max_results)
        if not titles:
            return SearchResponse((), effective_query, self.name)

        extracts = self._fetch_extracts([title for title, _ in titles])
        wikitext = self._fetch_wikitext([title for title, _ in titles])
        results: List[SearchResult] = []
        for title, _snippet in titles:
            extract = extracts.get(title, "")
            facts = _infobox_facts(wikitext.get(title, ""))
            content = extract.strip()
            if facts:
                content = (
                    f"{content}\n\nInfobox facts:\n" + "\n".join(facts)
                ).strip()
            if not content:
                continue
            results.append(
                SearchResult(
                    title=title,
                    url=_wikipedia_url(title),
                    content=content,
                    score=0.0,
                )
            )
        return SearchResponse(tuple(results), effective_query, self.name)

    def _get(self, params: dict) -> dict:
        try:
            response = httpx.get(
                WIKIPEDIA_API,
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchError(f"Wikipedia request failed: {exc}") from exc

    def _search_titles(self, query: str, limit: int) -> List[Tuple[str, str]]:
        payload = self._get(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max(1, min(limit, 10)),
                "srprop": "snippet",
                "format": "json",
                "formatversion": 2,
            }
        )
        pages = payload.get("query", {}).get("search", [])
        return [
            (str(page.get("title", "")), str(page.get("snippet", "")))
            for page in pages
            if page.get("title")
        ]

    def _suggestion(self, query: str, limit: int) -> Optional[str]:
        payload = self._get(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max(1, min(limit, 10)),
                "srinfo": "suggestion",
                "format": "json",
                "formatversion": 2,
            }
        )
        suggestion = payload.get("query", {}).get("searchinfo", {}).get("suggestion")
        return str(suggestion) if suggestion else None

    def _fetch_extracts(self, titles: Sequence[str]) -> dict[str, str]:
        if not titles:
            return {}
        payload = self._get(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exintro": 1,
                "exlimit": "max",
                "titles": "|".join(titles),
                "redirects": 1,
                "format": "json",
                "formatversion": 2,
            }
        )
        return {
            requested: str(page.get("extract", ""))
            for page, requested in _pages_for_titles(
                payload, titles, with_requested=True
            )
        }

    def _fetch_wikitext(self, titles: Sequence[str]) -> dict[str, str]:
        if not titles:
            return {}
        payload = self._get(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(titles),
                "redirects": 1,
                "format": "json",
                "formatversion": 2,
            }
        )
        texts: dict[str, str] = {}
        for page, requested in _pages_for_titles(payload, titles, with_requested=True):
            revisions = page.get("revisions") or []
            if not revisions:
                continue
            slots = revisions[0].get("slots", {})
            content = slots.get("main", {}).get("content", "")
            if content:
                texts[requested] = str(content)
        return texts


class TavilySearchProvider:
    name = "tavily-keyless"

    def __init__(self, timeout: float = 10.0) -> None:
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return True

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        headers = {
            "Content-Type": "application/json",
            "X-Tavily-Access-Mode": "keyless",
        }
        try:
            response = httpx.post(
                TAVILY_API,
                json={
                    "query": query,
                    "search_depth": "basic",
                    "max_results": max(1, min(max_results, 8)),
                    "include_answer": False,
                    "include_images": False,
                    "include_raw_content": False,
                },
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchError(f"Tavily request failed: {exc}") from exc

        results: List[SearchResult] = []
        for item in payload.get("results", []):
            url = str(item.get("url", ""))
            content = str(item.get("content", ""))
            if not url or not content:
                continue
            try:
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            results.append(
                SearchResult(
                    title=str(item.get("title") or url),
                    url=url,
                    content=content,
                    score=score,
                )
            )
        return SearchResponse(tuple(results), query, self.name)


class SearchService:
    def __init__(self, providers: Optional[Iterable[object]] = None) -> None:
        self.providers = list(providers) if providers is not None else _default_providers()

    @property
    def enabled(self) -> bool:
        return bool(self.providers)

    @property
    def provider_names(self) -> Tuple[str, ...]:
        return tuple(str(provider.name) for provider in self.providers)

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        for provider in self.providers:
            try:
                response = provider.search(query, max_results)
            except Exception:
                continue
            if response.results:
                return response
        return SearchResponse((), query, "+".join(self.provider_names) or "disabled")

    def search_all(self, query: str, max_results: int = 5) -> SearchResponse:
        results: List[SearchResult] = []
        seen: set[str] = set()
        providers: List[str] = []
        for provider in self.providers:
            try:
                response = provider.search(query, max_results)
            except Exception:
                continue
            if not response.results:
                continue
            providers.append(str(provider.name))
            for result in response.results:
                if result.url in seen:
                    for index, existing in enumerate(results):
                        if (
                            existing.url == result.url
                            and len(result.content) > len(existing.content)
                        ):
                            results[index] = result
                    continue
                seen.add(result.url)
                results.append(result)
        provider_name = "+".join(providers) or "disabled"
        return SearchResponse(tuple(results), query, provider_name)


def _default_providers() -> List[object]:
    mode = os.environ.get("ABHIAI_SEARCH_PROVIDER", "auto").strip().lower()
    if mode in {"off", "none", "disabled", "0"}:
        return []

    wikipedia = WikipediaSearchProvider()
    tavily = TavilySearchProvider()
    if mode in {"wiki", "wikipedia"}:
        return [wikipedia]
    if mode == "tavily":
        return [tavily]
    if mode in {"tavily-keyless", "keyless"}:
        return [tavily]
    if mode == "auto":
        if _env_flag("ABHIAI_SEARCH_KEYLESS", default=True):
            return [tavily, wikipedia]
        return [wikipedia]
    return [wikipedia]


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def _wikipedia_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))


def _pages_for_titles(
    payload: dict,
    titles: Sequence[str],
    with_requested: bool = False,
) -> List[Tuple[dict, str]]:
    query = payload.get("query", {})
    pages = {
        str(page.get("title", "")): page
        for page in query.get("pages", [])
        if page.get("title")
    }
    normalized = {
        str(item.get("from", "")): str(item.get("to", ""))
        for item in query.get("normalized", [])
    }
    redirects = {
        str(item.get("from", "")): str(item.get("to", ""))
        for item in query.get("redirects", [])
    }
    found: List[Tuple[dict, str]] = []
    for title in titles:
        key = normalized.get(title, title)
        key = redirects.get(key, key)
        page = pages.get(key)
        if page is None:
            continue
        found.append((page, title) if with_requested else (page, key))
    return found


def _infobox_facts(wikitext: str) -> List[str]:
    if not wikitext:
        return []
    facts: List[str] = []
    seen: set[str] = set()
    for line in wikitext.splitlines():
        match = _FACT_LINE.match(line.strip())
        if not match:
            continue
        key = match.group(1).strip().lower()
        if not key or key in _SKIP_FACT_KEYS:
            continue
        if re.search(
            r"\b(?:alt|caption|height|image|insignia|logo|map|native|"
            r"pushpin|width)\b",
            key,
        ):
            continue
        value = _clean_wikitext(match.group(2))
        if not value or len(value) > 220:
            continue
        label = _FACT_LABELS.get(key, key.replace("_", " "))
        fact = f"{label}: {value}"
        normalized = fact.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        facts.append(fact)
        if len(facts) >= 24:
            break
    return facts


def _clean_wikitext(value: str) -> str:
    text = _COMMENT.sub("", value)
    text = _REF.sub("", text)
    text = _FILE.sub("", text)
    text = _TEMPLATE_LINK.sub(lambda match: match.group(1), text)
    text = _TEMPLATE.sub("", text)
    text = _LINK.sub(lambda match: match.group(2) or match.group(1), text)
    text = _EXTERNAL_LINK.sub(lambda match: match.group(1) or "", text)
    text = _APOSTROPHES.sub("", text)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" |,;")


def is_search_enabled() -> bool:
    return SearchService().enabled
