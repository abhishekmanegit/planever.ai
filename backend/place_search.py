from __future__ import annotations

import math
from difflib import SequenceMatcher

from backend.route_graph import EDGES, PLACES, Place
from backend.trip_intent import normalise_text


def _degree(place_id: str) -> int:
    return sum(1 for edge in EDGES if edge.from_id == place_id or edge.to_id == place_id)


POPULAR_PLACES = sorted(PLACES.values(), key=lambda place: (-_degree(place.id), place.name))


def _option(place: Place, match: str | None = None, distance_km: float | None = None) -> dict:
    option = {
        "id": place.id,
        "name": place.name,
        "kind": place.kind,
        "state": place.state,
        "district": place.district,
        "label": ", ".join(part for part in (place.district, place.state) if part),
    }
    if match:
        option["match"] = match
    if distance_km is not None:
        option["distanceKm"] = round(distance_km, 1)
    return option


def _score_alias(query: str, alias: str) -> float:
    compact = normalise_text(alias)
    if not compact:
        return 0.0
    if compact == query:
        return 1.0
    if compact.startswith(query):
        return 0.94
    if len(compact) >= 3 and query.startswith(compact):
        return 0.88
    if len(query) >= 2 and f" {query} " in f" {compact} ":
        return 0.82
    if len(query) >= 2 and query in compact:
        return 0.74
    if len(query) >= 3:
        return SequenceMatcher(None, query, compact).ratio() * 0.68
    return 0.0


def _score_place(query: str, place: Place) -> tuple[float, str | None]:
    best_score = 0.0
    best_alias = None
    for alias in (place.name, *place.aliases):
        score = _score_alias(query, alias)
        if score > best_score:
            best_score = score
            best_alias = alias

    for field in (place.district, place.state):
        compact = normalise_text(field)
        if len(query) >= 3 and compact.startswith(query) and 0.56 > best_score:
            best_score = 0.56
            best_alias = field
    return best_score, best_alias


def suggest_places(query: str, limit: int = 8) -> list[dict]:
    if limit <= 0:
        return []
    compact = normalise_text(query)
    if not compact:
        return [_option(place) for place in POPULAR_PLACES[:limit]]

    ranked: list[tuple[float, str, dict]] = []
    for place in PLACES.values():
        score, match = _score_place(compact, place)
        if score >= 0.55:
            ranked.append((score, place.name.lower(), _option(place, match=match)))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [option for _, _, option in ranked[:limit]]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    value = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return radius * 2 * math.asin(math.sqrt(value))


def nearest_places(lat: float, lon: float, limit: int = 1) -> list[dict]:
    if limit <= 0:
        return []
    distances = [
        (_haversine_km(lat, lon, place.lat, place.lon), place) for place in PLACES.values()
    ]
    distances.sort(key=lambda item: (item[0], item[1].name))
    return [_option(place, distance_km=distance) for distance, place in distances[:limit]]
