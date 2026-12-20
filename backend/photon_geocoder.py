from __future__ import annotations

from functools import lru_cache

import httpx

from backend.place_search import nearest_places
from backend.trip_intent import normalise_text

PHOTON_URL = "https://photon.komoot.io/api/"
REQUEST_TIMEOUT = 3.0
USER_AGENT = "AbhiAI/0.1 (local educational route planner)"


@lru_cache(maxsize=256)
def _fetch_features(query: str, limit: int) -> list[dict]:
    response = httpx.get(
        PHOTON_URL,
        params={
            "q": query,
            "limit": limit,
            "lang": "en",
            "countrycode": "in",
            "dedupe": 1,
        },
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    features = payload.get("features", [])
    return features if isinstance(features, list) else []


def _feature_label(properties: dict) -> str:
    parts = [
        properties.get("county") or properties.get("city"),
        properties.get("state"),
    ]
    return ", ".join(str(part) for part in parts if part)


def search_places(query: str, limit: int = 6) -> list[dict]:
    compact = normalise_text(query)
    if limit <= 0 or len(compact) < 2:
        return []

    try:
        features = _fetch_features(query.strip(), limit)
    except (httpx.HTTPError, ValueError, TypeError):
        return []

    results: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for feature in features:
        properties = feature.get("properties") or {}
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates") or []
        if properties.get("countrycode") != "IN" or len(coordinates) < 2:
            continue

        lon, lat = float(coordinates[0]), float(coordinates[1])
        name = (
            properties.get("name")
            or properties.get("city")
            or properties.get("county")
            or properties.get("state")
        )
        if not name:
            continue

        label = _feature_label(properties)
        key = (str(name).lower(), label.lower())
        if key in seen:
            continue
        seen.add(key)

        nearest = nearest_places(lat, lon, limit=1)
        closest = nearest[0] if nearest else None
        results.append(
            {
                "id": f"osm-{properties.get('osm_type', 'place')}-{properties.get('osm_id', len(results))}",
                "name": str(name),
                "kind": str(properties.get("osm_value") or properties.get("type") or "place"),
                "state": str(properties.get("state") or ""),
                "district": str(properties.get("county") or properties.get("city") or ""),
                "label": label,
                "lat": lat,
                "lon": lon,
                "distanceKm": closest["distanceKm"] if closest else None,
                "nearestPlace": closest["name"] if closest else "",
                "nearestPlaceId": closest["id"] if closest else "",
                "source": "OpenStreetMap",
            }
        )
        if len(results) >= limit:
            break
    return results
