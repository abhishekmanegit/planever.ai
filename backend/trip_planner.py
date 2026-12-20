from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Iterator

from backend.photon_geocoder import search_places as search_global_places
from backend.ranker import load_ranker, ranker_status, route_features, score_features
from backend.route_overlays import RouteOverlayStore
from backend.route_sources import RouteSourceStatusStore
from backend.route_graph import GRAPH, GRAPH_META, PLACES, Edge
from backend.trip_intent import (
    TripIntent,
    intent_summary,
    normalise_text,
    parse_trip_query,
    resolve_place_fragment,
    unique_modes,
)

PREFERENCES = {"fastest", "cheapest", "least_transfers", "comfortable"}
TRAVELER_PROFILES = {"regular", "family", "senior", "budget"}
CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}

MODE_LABELS = {
    "train": "Train",
    "bus": "Bus",
    "auto": "Auto",
    "cab": "Cab",
    "walk": "Walk",
}


def resolve_place(query: str) -> str | None:
    return resolve_place_fragment(query)


def _transfer_buffer(previous: Edge | None, current: Edge) -> int:
    if previous is None:
        return 8 if current.mode in {"train", "bus"} else 0
    if previous.mode == current.mode == "train":
        return 18
    if previous.mode == current.mode == "bus":
        return 14
    return 6


def _paths(
    origin: str,
    destination: str,
    *,
    avoid_modes: set[str] | None = None,
    require_modes: set[str] | None = None,
    required_nodes: set[str] | None = None,
    max_legs: int = 8,
    max_duration: int = 2600,
    max_paths: int = 6000,
) -> Iterator[list[Edge]]:
    avoid_modes = avoid_modes or set()
    require_modes = require_modes or set()
    required_nodes = required_nodes or set()
    stack: list[tuple[str, list[Edge], int, set[str]]] = [(origin, [], 0, {origin})]
    yielded = 0

    while stack:
        node, edges, duration, seen = stack.pop()
        if node == destination and edges:
            modes = {edge.mode for edge in edges}
            if required_nodes <= seen and require_modes <= modes:
                yield edges
                yielded += 1
                if yielded >= max_paths:
                    return
            continue
        if len(edges) >= max_legs or duration >= max_duration:
            continue
        for edge in GRAPH.get(node, []):
            if edge.to_id in seen or edge.mode in avoid_modes:
                continue
            next_duration = (
                duration + edge.duration_min + _transfer_buffer(edges[-1] if edges else None, edge)
            )
            if next_duration > max_duration:
                continue
            stack.append((edge.to_id, [*edges, edge], next_duration, {*seen, edge.to_id}))


@lru_cache(maxsize=128)
def _cached_paths(
    origin: str,
    destination: str,
    avoid_modes: frozenset[str],
    require_modes: frozenset[str],
    required_nodes: frozenset[str],
    max_legs: int = 8,
    max_duration: int = 2600,
    max_paths: int = 6000,
) -> tuple[tuple[Edge, ...], ...]:
    return tuple(
        tuple(edges)
        for edges in _paths(
            origin,
            destination,
            avoid_modes=set(avoid_modes),
            require_modes=set(require_modes),
            required_nodes=set(required_nodes),
            max_legs=max_legs,
            max_duration=max_duration,
            max_paths=max_paths,
        )
    )


def _route_id(edges: Sequence[Edge]) -> str:
    raw = "|".join(edge.id for edge in edges)
    return f"route-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:10]}"


def _score(route: dict, preference: str, traveler_profile: str = "regular") -> float:
    duration = route["totalDurationMin"]
    fare = route["totalFareInr"]
    transfers = route["transfers"]
    comfort = route["averageComfort"]
    reliability = route["averageReliability"]
    modes = set(route["modes"])
    confidence_bonus = {"high": 2, "medium": 0, "low": -4}[route["dataConfidence"]]

    if traveler_profile == "senior":
        return (
            110
            + comfort * 18
            + reliability * 7
            - transfers * 14
            - duration / 420
            - fare / 1000
            + confidence_bonus
            - (12 if "walk" in modes else 0)
            - (8 if "auto" in modes else 0)
        )
    if traveler_profile == "family":
        return (
            100
            + comfort * 14
            + reliability * 5
            - transfers * 10
            - duration / 360
            - fare / 800
            + confidence_bonus
            - (6 if "auto" in modes else 0)
        )
    if traveler_profile == "budget":
        return 150 - fare / 6 - duration / 220 - transfers * 3 + reliability + confidence_bonus
    if preference == "cheapest":
        return 140 - fare / 8 - duration / 180 - transfers * 4 + reliability + confidence_bonus
    if preference == "least_transfers":
        return 145 - transfers * 22 - duration / 260 - fare / 500 + reliability + confidence_bonus
    if preference == "comfortable":
        return (
            80
            + comfort * 12
            + reliability * 4
            - transfers * 6
            - duration / 300
            - fare / 500
            + confidence_bonus
        )
    return (
        150
        - duration / 12
        - transfers * 4
        - fare / 90
        + reliability * 2
        + comfort
        + confidence_bonus
    )


def _format_duration(minutes: int) -> str:
    hours, mins = divmod(minutes, 60)
    if hours >= 24:
        days, hours = divmod(hours, 24)
        return f"{days}d {hours}h {mins}m"
    return f"{hours}h {mins}m"


def _route_title(edges: list[Edge]) -> str:
    modes = list(dict.fromkeys(edge.mode for edge in edges))
    if len(edges) == 1:
        return f"Direct {MODE_LABELS[edges[0].mode]}"
    return " + ".join(MODE_LABELS[mode] for mode in modes)


def _route_summary(route: dict) -> str:
    modes = " + ".join(MODE_LABELS[mode] for mode in route["modes"])
    change_text = (
        "no change"
        if route["transfers"] == 0
        else f"{route['transfers']} change{'s' if route['transfers'] > 1 else ''}"
    )
    return f"{modes} · {_format_duration(route['totalDurationMin'])} · ₹{route['totalFareInr']} · {change_text}"


def _highlights(route: dict) -> list[str]:
    items = []
    if route["transfers"] == 0:
        items.append("No transfer: walk on and relax")
    if route["totalFareInr"] <= 500:
        items.append("Budget-friendly")
    if "bus" not in route["modes"] and "cab" not in route["modes"]:
        items.append("Mostly rail, less traffic uncertainty")
    if "cab" in route["modes"]:
        items.append("Door-to-door comfort")
    if route["dataConfidence"] == "high":
        items.append("Backed by the strongest available data")
    if not items:
        items.append("Balanced mix of time and cost")
    return items


def _warnings(route: dict) -> list[str]:
    items = ["Indicative timings and fares; confirm before travel."]
    if route["dataConfidence"] == "low":
        items.append("Low-data-confidence route: verify locally before depending on it.")
    if route["totalDurationMin"] >= 1080:
        items.append("Long journey: carry food, water, and a power bank.")
    if route["transfers"] >= 2:
        items.append("Multiple changes: keep at least 30 minutes buffer on the ground.")
    if "auto" in route["modes"]:
        items.append("For autos, settle the fare or use the prepaid counter first.")
    if "bus" in route["modes"]:
        items.append("Bus comfort varies by operator; check live tracking.")
    return items


def _ranking_notes(
    route: dict,
    preference: str,
    traveler_profile: str,
    intent: TripIntent,
) -> list[str]:
    labels = {
        "fastest": "shortest travel time",
        "cheapest": "lowest fare",
        "least_transfers": "fewest changes",
        "comfortable": "comfort and reliability",
    }
    notes = [f"Ranked for {labels[preference]}."]
    profile_notes = {
        "family": "Family profile added weight to comfort and fewer changes.",
        "senior": "Senior profile added weight to comfort, reliability, and easy transfers.",
        "budget": "Budget profile added weight to the lowest fare.",
    }
    if traveler_profile in profile_notes:
        notes.append(profile_notes[traveler_profile])
    if intent.via:
        names = [PLACES[place].name for place in intent.via if place in PLACES]
        if names:
            notes.append("Includes your requested stop: " + ", ".join(names) + ".")
    if intent.avoid_modes:
        avoided = ", ".join(MODE_LABELS[mode] for mode in intent.avoid_modes if mode in MODE_LABELS)
        if avoided:
            notes.append(f"Filtered out routes using {avoided}.")
    if intent.require_modes:
        preferred = ", ".join(
            MODE_LABELS[mode] for mode in intent.require_modes if mode in MODE_LABELS
        )
        if preferred:
            notes.append(f"Kept routes that include {preferred}.")
    if route["dataConfidence"] == "high":
        notes.append("Uses the strongest available source data.")
    return notes


def _build_route(edges: Sequence[Edge], preference: str) -> dict:
    legs = []
    total_duration = 0
    total_fare = 0
    comfort_sum = 0
    reliability_sum = 0

    for position, edge in enumerate(edges):
        wait = _transfer_buffer(edges[position - 1] if position else None, edge)
        duration = edge.duration_min + wait
        total_duration += duration
        total_fare += edge.fare_inr
        comfort_sum += edge.comfort
        reliability_sum += edge.reliability
        legs.append(
            {
                "edgeId": edge.id,
                "from": PLACES[edge.from_id].name,
                "to": PLACES[edge.to_id].name,
                "mode": edge.mode,
                "service": edge.service,
                "distanceKm": round(edge.distance_km, 1),
                "durationMin": duration,
                "waitMin": wait,
                "fareInr": edge.fare_inr,
                "frequency": edge.frequency,
                "comfort": edge.comfort,
                "reliability": edge.reliability,
                "source": edge.source,
                "dataConfidence": edge.confidence,
                "verified": edge.verified,
                "note": edge.note,
            }
        )

    data_confidence = min(
        (edge.confidence for edge in edges), key=lambda value: CONFIDENCE_RANK[value]
    )
    route = {
        "id": _route_id(edges),
        "title": _route_title(edges),
        "legs": legs,
        "totalDurationMin": total_duration,
        "totalFareInr": total_fare,
        "transfers": len(edges) - 1,
        "modes": list(dict.fromkeys(edge.mode for edge in edges)),
        "confidence": (
            "high"
            if len(edges) == 1 or all(edge.reliability >= 4 for edge in edges)
            else "medium"
        ),
        "dataConfidence": data_confidence,
        "provenance": list(dict.fromkeys(edge.source for edge in edges)),
        "averageComfort": round(comfort_sum / len(edges), 1),
        "averageReliability": round(reliability_sum / len(edges), 1),
        "highlights": [],
        "warnings": [],
        "rankReasons": [],
        "summary": "",
        "score": 0.0,
    }
    route["score"] = round(_score(route, preference), 1)
    route["summary"] = _route_summary(route)
    route["highlights"] = _highlights(route)
    route["warnings"] = _warnings(route)
    return route


def _best_for(routes: list[dict]) -> dict[str, str]:
    if not routes:
        return {}
    return {
        "fastest": min(routes, key=lambda route: route["totalDurationMin"])["id"],
        "cheapest": min(routes, key=lambda route: route["totalFareInr"])["id"],
        "leastTransfers": min(routes, key=lambda route: route["transfers"])["id"],
        "comfortable": max(routes, key=lambda route: route["averageComfort"])["id"],
    }


def _graph_meta() -> dict:
    return {
        "generatedAt": GRAPH_META.get("generated_at"),
        "inputDigest": GRAPH_META.get("input_digest"),
        "counts": GRAPH_META.get("counts", {}),
        "sources": [
            {
                "id": source["id"],
                "name": source["name"],
                "url": source["url"],
                "license": source["license"],
                "kind": source["kind"],
                "redistributable": source["redistributable"],
            }
            for source in GRAPH_META.get("sources", [])
        ],
    }


def _apply_overlays(routes: list[dict], updates: dict[str, dict[str, Any]]) -> None:
    for route in routes:
        adjusted = 0
        sources: set[str] = set()
        for leg in route["legs"]:
            update = updates.get(leg.get("edgeId"))
            if not update:
                continue
            if "durationMin" in update:
                leg["durationMin"] = update["durationMin"] + leg["waitMin"]
            if "fareInr" in update:
                leg["fareInr"] = update["fareInr"]
            if "frequency" in update:
                leg["frequency"] = update["frequency"]
            if "confidence" in update:
                leg["dataConfidence"] = update["confidence"]
            if "note" in update:
                leg["note"] = update["note"]
            leg["overlayApplied"] = True
            leg["overlaySourceId"] = update["sourceId"]
            sources.add(update["sourceId"])
            adjusted += 1
        route["overlayApplied"] = adjusted > 0
        route["overlayAdjustments"] = adjusted
        route["overlaySources"] = sorted(sources)
        if not adjusted:
            continue
        route["totalDurationMin"] = sum(leg["durationMin"] for leg in route["legs"])
        route["totalFareInr"] = sum(leg["fareInr"] for leg in route["legs"])
        route["dataConfidence"] = min(
            (leg["dataConfidence"] for leg in route["legs"]),
            key=lambda value: CONFIDENCE_RANK[value],
        )
        route["confidence"] = (
            "high"
            if len(route["legs"]) == 1 or all(leg["reliability"] >= 4 for leg in route["legs"])
            else "medium"
        )
        route["summary"] = _route_summary(route)
        route["highlights"] = _highlights(route)
        route["warnings"] = _warnings(route)
        route["warnings"].append(
            f"{adjusted} leg(s) use a local licensed export; confirm before travel."
        )


def _attach_source_freshness(routes: list[dict], status_summary: dict | None = None) -> dict:
    summary = status_summary or RouteSourceStatusStore().summary()
    statuses = {source["name"]: source for source in summary.get("sources", [])}
    attention_states = {"stale", "unreachable", "blocked"}
    for route in routes:
        issues: list[str] = []
        checked = 0
        for leg in route["legs"]:
            check = statuses.get(leg["source"])
            if not check:
                continue
            checked += 1
            leg["sourceCheck"] = {
                "id": check["id"],
                "state": check["state"],
                "checkedAt": check["checkedAt"],
                "checkAgeDays": check["checkAgeDays"],
                "httpStatus": check["httpStatus"],
                "message": check["message"],
            }
            if check["state"] in attention_states:
                issue = f"{leg['source']}: {check['message']}"
                if issue not in issues:
                    issues.append(issue)
        state = "attention" if issues else ("unknown" if not checked else "ok")
        route["sourceFreshness"] = {
            "state": state,
            "attention": issues,
            "legsChecked": checked,
        }
        if issues:
            route["warnings"].append(
                "Source freshness needs attention: " + "; ".join(issues[:2]) + "."
            )
    return summary


def _validate_choice(value: str, allowed: set[str], label: str) -> str:
    canonical = normalise_text(value).replace(" ", "_")
    if canonical not in allowed:
        raise ValueError(f"Unknown {label}: {value}")
    return canonical


def _validate_modes(values: list[str], label: str) -> list[str]:
    cleaned = unique_modes(values)
    unknown = [mode for mode in cleaned if mode not in MODE_LABELS]
    if unknown:
        raise ValueError(f"Unknown {label}: {', '.join(unknown)}")
    return cleaned


def plan_trip(
    origin_query: str | None = None,
    destination_query: str | None = None,
    preference: str | None = None,
    limit: int = 4,
    *,
    query: str | None = None,
    avoid_modes: list[str] | None = None,
    require_modes: list[str] | None = None,
    via: list[str] | None = None,
    traveler_profile: str | None = None,
    geocode_fallback: bool = False,
) -> dict:
    intent = parse_trip_query(query or "")
    geocode_notes: list[str] = []

    def resolve_with_fallback(value: str) -> str | None:
        resolved = resolve_place(value)
        if resolved:
            return resolved
        if not geocode_fallback:
            return None
        matches = search_global_places(value, limit=1)
        nearest = matches[0] if matches else None
        if nearest and nearest.get("nearestPlaceId"):
            geocode_notes.append(
                f"{value} mapped to nearest supported stop {nearest['nearestPlace']}"
            )
            return nearest["nearestPlaceId"]
        return None
    effective_preference = _validate_choice(
        preference or intent.preference or "fastest", PREFERENCES, "preference"
    )
    profile = _validate_choice(
        traveler_profile or intent.traveler_profile or "regular",
        TRAVELER_PROFILES,
        "traveler profile",
    )
    avoid = _validate_modes(
        avoid_modes if avoid_modes is not None else intent.avoid_modes,
        "avoid mode",
    )
    require = _validate_modes(
        require_modes if require_modes is not None else intent.require_modes,
        "required mode",
    )

    raw_via = via if via is not None else intent.via
    via_ids: list[str] = []
    for place in raw_via:
        resolved = resolve_with_fallback(place)
        if resolved is None:
            raise ValueError(f"Could not understand via place: {place}")
        if resolved not in via_ids:
            via_ids.append(resolved)

    origin = (
        resolve_with_fallback(origin_query)
        if origin_query
        else resolve_with_fallback(intent.origin or intent.origin_text or "")
    )
    destination = (
        resolve_with_fallback(destination_query)
        if destination_query
        else resolve_with_fallback(intent.destination or intent.destination_text or "")
    )
    if origin is None:
        raise ValueError(
            f"Could not understand origin: {origin_query or intent.origin_text or query or ''}"
        )
    if destination is None:
        raise ValueError(
            "Could not understand destination: "
            f"{destination_query or intent.destination_text or query or ''}"
        )
    if origin == destination:
        raise ValueError("Origin and destination must be different.")

    candidates = [
        _build_route(edges, effective_preference)
        for edges in _cached_paths(
            origin,
            destination,
            frozenset(avoid),
            frozenset(require),
            frozenset(via_ids),
        )
    ]
    if not candidates:
        raise ValueError("No route matches these filters in the current graph.")

    overlay_summary, overlay_updates = RouteOverlayStore().load()
    _apply_overlays(candidates, overlay_updates)
    if overlay_summary["overall"] == "attention":
        for route in candidates:
            route["warnings"].append(
                "A local route export is stale or invalid and was ignored; check /route_overlays/status."
            )

    ranker = load_ranker()
    for route in candidates:
        route["score"] = round(_score(route, effective_preference, profile), 1)
        delta = 0.0
        if ranker:
            features = route_features(route, {"preference": effective_preference}, profile)
            delta = max(-1.5, min(1.5, round(score_features(features, ranker), 3)))
            route["learnedDelta"] = delta
            route["score"] = round(route["score"] + delta, 1)
        else:
            route["learnedDelta"] = 0.0
    candidates.sort(key=lambda route: route["score"], reverse=True)
    selected = []
    signatures = set()
    for route in candidates:
        signature = (
            route["modes"][0],
            len(route["legs"]),
            "cab" in route["modes"],
            "bus" in route["modes"],
        )
        if signature in signatures:
            continue
        selected.append(route)
        signatures.add(signature)
        if len(selected) >= limit:
            break

    direct = next((route for route in candidates if route["transfers"] == 0), None)
    if direct and direct not in selected:
        if len(selected) >= limit:
            selected[-1] = direct
        else:
            selected.append(direct)

    best_for = _best_for(selected)
    for route in selected:
        labels = []
        for key, label in (
            ("fastest", "Fastest"),
            ("cheapest", "Cheapest"),
            ("leastTransfers", "Fewest changes"),
            ("comfortable", "Most comfortable"),
        ):
            if best_for.get(key) == route["id"]:
                labels.append(label)
        if labels:
            route["highlights"] = [*labels, *route["highlights"]]

    source_checks = _attach_source_freshness(selected)

    intent.origin = origin
    intent.destination = destination
    intent.via = via_ids
    intent.preference = effective_preference
    intent.traveler_profile = profile
    intent.avoid_modes = avoid
    intent.require_modes = require
    intent.summary = intent_summary(intent)
    if geocode_notes:
        intent.summary = f"{intent.summary}; {'; '.join(geocode_notes)}"
    for route in selected:
        route["rankReasons"] = _ranking_notes(route, effective_preference, profile, intent)
        if ranker and abs(route["learnedDelta"]) >= 0.001:
            route["rankReasons"].append(
                "Local feedback ranker adjusted this route by "
                f"{route['learnedDelta']:+.3f}."
            )

    return {
        "origin": {
            "id": origin,
            "name": PLACES[origin].name,
            "kind": PLACES[origin].kind,
            "state": PLACES[origin].state,
        },
        "destination": {
            "id": destination,
            "name": PLACES[destination].name,
            "kind": PLACES[destination].kind,
            "state": PLACES[destination].state,
        },
        "preference": effective_preference,
        "intent": intent.to_dict(),
        "filters": {
            "avoidModes": avoid,
            "requireModes": require,
            "via": [PLACES[place].name for place in via_ids if place in PLACES],
            "travelerProfile": profile,
        },
        "alternatives": selected,
        "bestFor": best_for,
        "graphMeta": _graph_meta(),
        "sourceChecks": source_checks,
        "overlays": overlay_summary,
        "ranker": ranker_status(),
        "disclaimer": (
            "Phase 2 intent parsing over the Phase 1 route graph with indicative "
            "timings and fares. Source checks confirm URL reachability only. "
            "Confirm live schedules, fares, and safety before travelling."
        ),
    }
