from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ROUTE_DIR = ROOT / "data" / "routes"
OUTPUT = ROUTE_DIR / "graph.json"

ALLOWED_MODES = {"train", "bus", "auto", "cab", "walk"}
ALLOWED_CONFIDENCE = {"high", "medium", "low"}
PLACE_REQUIRED = {
    "id",
    "name",
    "kind",
    "state",
    "district",
    "lat",
    "lon",
    "aliases",
    "source_id",
    "confidence",
}
EDGE_REQUIRED = {
    "from",
    "to",
    "mode",
    "service",
    "duration_min",
    "fare_inr",
    "distance_km",
    "frequency",
    "comfort",
    "reliability",
    "source_id",
    "confidence",
    "verified",
}


def load_json(name: str) -> dict[str, Any]:
    path = ROUTE_DIR / name
    if not path.exists():
        raise SystemExit(f"Missing route data file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc


def require_schema(payload: dict[str, Any], name: str) -> None:
    if payload.get("schema_version") != 1:
        raise SystemExit(f"{name} must use schema_version 1")


def validate_sources(sources: dict[str, Any]) -> set[str]:
    require_schema(sources, "sources.json")
    ids: set[str] = set()
    for source in sources.get("sources", []):
        source_id = source.get("id")
        if not source_id or source_id in ids:
            raise SystemExit(f"Duplicate or missing source id: {source_id}")
        for field in ("name", "license", "kind", "redistributable", "use"):
            if field not in source:
                raise SystemExit(f"Source {source_id} missing field: {field}")
        ids.add(source_id)
    if not ids:
        raise SystemExit("sources.json has no sources")
    return ids


def validate_places(places: dict[str, Any], source_ids: set[str]) -> list[dict[str, Any]]:
    require_schema(places, "places.json")
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for place in places.get("places", []):
        missing = PLACE_REQUIRED - place.keys()
        if missing:
            raise SystemExit(f"Place {place.get('id')} missing: {sorted(missing)}")
        place_id = place["id"]
        if place_id in seen:
            raise SystemExit(f"Duplicate place id: {place_id}")
        if place["source_id"] not in source_ids:
            raise SystemExit(f"Place {place_id} has unknown source: {place['source_id']}")
        if place["confidence"] not in ALLOWED_CONFIDENCE:
            raise SystemExit(f"Place {place_id} has invalid confidence: {place['confidence']}")
        if not isinstance(place["aliases"], list) or not place["aliases"]:
            raise SystemExit(f"Place {place_id} needs aliases")
        if not -90 <= place["lat"] <= 90 or not -180 <= place["lon"] <= 180:
            raise SystemExit(f"Place {place_id} has invalid coordinates")
        seen.add(place_id)
        result.append(place)
    if not result:
        raise SystemExit("places.json has no places")
    return result


def validate_edges(
    edges: dict[str, Any],
    place_ids: set[str],
    source_ids: set[str],
) -> list[dict[str, Any]]:
    require_schema(edges, "edges.json")
    seen: set[tuple[str, str, str, str]] = set()
    result: list[dict[str, Any]] = []
    for edge in edges.get("edges", []):
        missing = EDGE_REQUIRED - edge.keys()
        if missing:
            raise SystemExit(f"Edge {edge.get('from')}->{edge.get('to')} missing: {sorted(missing)}")
        start = edge["from"]
        end = edge["to"]
        if start not in place_ids or end not in place_ids:
            raise SystemExit(f"Edge has unknown endpoint: {start}->{end}")
        if start == end:
            raise SystemExit(f"Edge cannot loop: {start}->{end}")
        if edge["mode"] not in ALLOWED_MODES:
            raise SystemExit(f"Edge {start}->{end} has invalid mode: {edge['mode']}")
        if edge["source_id"] not in source_ids:
            raise SystemExit(f"Edge {start}->{end} has unknown source: {edge['source_id']}")
        if edge["confidence"] not in ALLOWED_CONFIDENCE:
            raise SystemExit(f"Edge {start}->{end} has invalid confidence: {edge['confidence']}")
        if edge["duration_min"] <= 0 or edge["distance_km"] <= 0 or edge["fare_inr"] < 0:
            raise SystemExit(f"Edge {start}->{end} has invalid numeric values")
        if not 1 <= edge["comfort"] <= 5 or not 1 <= edge["reliability"] <= 5:
            raise SystemExit(f"Edge {start}->{end} has invalid comfort/reliability")
        key = (start, end, edge["mode"], edge["service"])
        if key in seen:
            raise SystemExit(f"Duplicate edge: {key}")
        seen.add(key)
        result.append(edge)
    if not result:
        raise SystemExit("edges.json has no edges")
    return result


def input_digest(payloads: dict[str, Any]) -> str:
    canonical = json.dumps(payloads, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compile_graph() -> dict[str, Any]:
    sources = load_json("sources.json")
    places_payload = load_json("places.json")
    edges_payload = load_json("edges.json")

    source_ids = validate_sources(sources)
    places = validate_places(places_payload, source_ids)
    place_ids = {place["id"] for place in places}
    edges = validate_edges(edges_payload, place_ids, source_ids)
    digest = input_digest(
        {"sources": sources, "places": places_payload, "edges": edges_payload}
    )

    compiled_edges: list[dict[str, Any]] = []
    for index, edge in enumerate(edges):
        directions = [("f", edge["from"], edge["to"])]
        if not edge.get("one_way", False):
            directions.append(("r", edge["to"], edge["from"]))
        for suffix, start, end in directions:
            compiled_edges.append(
                {
                    "id": f"edge-{index:04d}-{suffix}",
                    "from": start,
                    "to": end,
                    "mode": edge["mode"],
                    "service": edge["service"],
                    "duration_min": edge["duration_min"],
                    "fare_inr": edge["fare_inr"],
                    "distance_km": edge["distance_km"],
                    "frequency": edge["frequency"],
                    "comfort": edge["comfort"],
                    "reliability": edge["reliability"],
                    "source_id": edge["source_id"],
                    "confidence": edge["confidence"],
                    "verified": edge["verified"],
                    "note": edge.get("note", ""),
                }
            )

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_digest": digest,
        "counts": {
            "sources": len(source_ids),
            "places": len(places),
            "source_edges": len(edges),
            "compiled_edges": len(compiled_edges),
        },
        "sources": sources["sources"],
        "places": places,
        "edges": compiled_edges,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify graph.json matches inputs")
    args = parser.parse_args()

    graph = compile_graph()
    if args.check:
        if not OUTPUT.exists():
            raise SystemExit(f"Missing compiled graph: {OUTPUT}")
        existing = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if existing.get("input_digest") != graph["input_digest"]:
            raise SystemExit("graph.json is stale; run python scripts/build_route_graph.py")
        print(f"graph.json is current ({graph['input_digest'][:12]})")
        return

    OUTPUT.write_text(
        json.dumps(graph, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    counts = graph["counts"]
    print(
        f"Wrote {OUTPUT.relative_to(ROOT)}: "
        f"{counts['places']} places, {counts['source_edges']} source edges, "
        f"{counts['compiled_edges']} compiled edges"
    )


if __name__ == "__main__":
    main()
