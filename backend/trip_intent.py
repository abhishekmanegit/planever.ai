from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Iterable

from backend.route_graph import PLACES

MODE_TERMS = {
    "train": ("train", "trains", "rail"),
    "bus": ("bus", "buses"),
    "auto": ("auto", "autos", "rickshaw", "rickshaws", "auto rickshaw"),
    "cab": ("cab", "cabs", "taxi", "taxis"),
    "walk": ("walk", "walking", "on foot"),
}

PREFERENCE_LABELS = {
    "fastest": "fastest",
    "cheapest": "lowest fare",
    "least_transfers": "fewest changes",
    "comfortable": "comfort",
}

PROFILE_LABELS = {
    "regular": "regular traveller",
    "family": "family traveller",
    "senior": "senior traveller",
    "budget": "budget traveller",
}


@dataclass
class TripIntent:
    query: str = ""
    origin: str | None = None
    destination: str | None = None
    origin_text: str | None = None
    destination_text: str | None = None
    via: list[str] = field(default_factory=list)
    preference: str | None = None
    avoid_modes: list[str] = field(default_factory=list)
    require_modes: list[str] = field(default_factory=list)
    traveler_profile: str = "regular"
    summary: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def normalise_text(value: str) -> str:
    cleaned = "".join(char if char.isalnum() else " " for char in value.lower())
    return " ".join(cleaned.split())


def _alias_entries() -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for place in PLACES.values():
        for alias in (place.name, *place.aliases):
            compact = normalise_text(alias)
            if compact:
                entries.append((compact, place.id))
    return sorted(entries, key=lambda item: (-len(item[0].split()), -len(item[0])))


ALIAS_ENTRIES = _alias_entries()


def _whole_word(term: str) -> str:
    return rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"


def resolve_place_fragment(value: str) -> str | None:
    compact = normalise_text(value)
    if not compact:
        return None
    for alias, place_id in ALIAS_ENTRIES:
        if re.search(_whole_word(alias), compact):
            return place_id

    best_id = None
    best_score = 0.0
    for alias, place_id in ALIAS_ENTRIES:
        score = SequenceMatcher(None, compact, alias).ratio()
        if alias in compact or compact in alias:
            score += 0.2
        if score > best_score:
            best_score = score
            best_id = place_id
    return best_id if best_score >= 0.74 else None


def _split_via(value: str) -> tuple[str, str | None]:
    match = re.search(r"\s+(?:via|through)\s+(.+)$", value)
    if not match:
        return value.strip(), None
    return value[: match.start()].strip(), match.group(1).strip()


def _split_via_values(value: str) -> list[str]:
    parts = re.split(r"\s*(?:,|;|->|>|\band\b|\bthen\b)\s*", value)
    return [part for part in parts if part.strip()]


def _extract_segments(query: str) -> tuple[str, str, str | None]:
    compact = normalise_text(query)
    patterns = (
        (r"\bfrom\s+(.+?)\s+to\s+(.+)$", "origin_first"),
        (r"\b(?:reach|get to|go to|travel to)\s+(.+?)\s+from\s+(.+)$", "destination_first"),
        (r"\bto\s+(.+?)\s+from\s+(.+)$", "destination_first"),
        (r"^(.+?)\s+(?:to|se)\s+(.+)$", "origin_first"),
    )
    for pattern, order in patterns:
        match = re.search(pattern, compact)
        if not match:
            continue
        first, second = match.group(1), match.group(2)
        if order == "origin_first":
            origin, destination = first, second
        else:
            destination, origin = first, second
        destination, via = _split_via(destination)
        origin, origin_via = _split_via(origin)
        if via and origin_via:
            via = f"{origin_via} and {via}"
        elif origin_via:
            via = origin_via
        return origin, destination, via
    return "", "", None


def _terms(mode: str) -> str:
    return "|".join(mode_term.replace(" ", r"\s+") for mode_term in MODE_TERMS[mode])


def _find_modes(query: str, negative: bool) -> list[str]:
    compact = normalise_text(query)
    intro = (
        r"avoid|avoiding|skip|skipping|without|no|not"
        if negative
        else r"prefer|preferring|take|taking|by|only"
    )
    found: list[str] = []
    window_pattern = (
        rf"\b(?:{intro})\s+(?:a\s+|the\s+|any\s+)?(.{{0,60}}?)"
        r"(?=[,;]|\s+via\b|\s+through\b|\s+to\b|\s+from\b|$)"
    )
    for match in re.finditer(window_pattern, compact):
        window = match.group(1)
        for mode in MODE_TERMS:
            if re.search(rf"\b(?:{_terms(mode)})\b", window) and mode not in found:
                found.append(mode)
    if negative:
        for mode in MODE_TERMS:
            if re.search(rf"\b(?:{_terms(mode)})\s+nahi\b", compact) and mode not in found:
                found.append(mode)
    else:
        for mode in MODE_TERMS:
            if re.search(rf"\b(?:{_terms(mode)})\s+(?:se|preferred)\b", compact) and mode not in found:
                found.append(mode)
    return found


def _find_preference(query: str) -> str | None:
    compact = normalise_text(query)
    if re.search(
        r"\b(?:cheap|cheapest|budget|low cost|low fare|sasta|kam kharcha|kam kharch)\b",
        compact,
    ):
        return "cheapest"
    if re.search(r"\b(?:direct|no change|single change|fewest changes|less changes)\b", compact):
        return "least_transfers"
    if re.search(r"\b(?:comfort|comfortable|family|senior|elderly|elder|ac|luxury)\b", compact):
        return "comfortable"
    if re.search(r"\b(?:fast|fastest|quick|quickest|shortest time|jaldi)\b", compact):
        return "fastest"
    return None


def _find_profile(query: str) -> str:
    compact = normalise_text(query)
    if re.search(r"\b(?:senior|elderly|elder|parents|grandparents|senior citizen)\b", compact):
        return "senior"
    if re.search(r"\b(?:family|families|kids|children|child|baby)\b", compact):
        return "family"
    if re.search(r"\b(?:budget|cheap|low cost|sasta|kam kharcha)\b", compact):
        return "budget"
    return "regular"


def _place_name(place_id: str | None) -> str | None:
    if place_id and place_id in PLACES:
        return PLACES[place_id].name
    return place_id


def intent_summary(intent: TripIntent) -> str:
    parts: list[str] = []
    if intent.origin and intent.destination:
        parts.append(f"{_place_name(intent.origin)} → {_place_name(intent.destination)}")
    if intent.preference:
        parts.append(f"ranked for {PREFERENCE_LABELS[intent.preference]}")
    if intent.traveler_profile != "regular":
        parts.append(PROFILE_LABELS[intent.traveler_profile])
    if intent.via:
        parts.append("via " + ", ".join(_place_name(place) or place for place in intent.via))
    if intent.avoid_modes:
        parts.append("avoiding " + ", ".join(intent.avoid_modes))
    if intent.require_modes:
        parts.append("preferring " + ", ".join(intent.require_modes))
    return " · ".join(parts)


def parse_trip_query(query: str) -> TripIntent:
    intent = TripIntent(query=query.strip())
    if not query.strip():
        return intent

    origin_text, destination_text, via_text = _extract_segments(query)
    intent.origin_text = origin_text or None
    intent.destination_text = destination_text or None
    intent.origin = resolve_place_fragment(origin_text)
    intent.destination = resolve_place_fragment(destination_text)
    if via_text:
        via_ids = (resolve_place_fragment(part) for part in _split_via_values(via_text))
        intent.via = list(dict.fromkeys(place for place in via_ids if place))

    intent.preference = _find_preference(query)
    intent.traveler_profile = _find_profile(query)
    intent.avoid_modes = _find_modes(query, negative=True)
    intent.require_modes = _find_modes(query, negative=False)
    intent.summary = intent_summary(intent)
    return intent


def unique_modes(values: Iterable[str] | None) -> list[str]:
    if not values:
        return []
    return list(dict.fromkeys(value.lower() for value in values))
