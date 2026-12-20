from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GRAPH_PATH = Path(__file__).resolve().parents[1] / "data" / "routes" / "graph.json"


@dataclass(frozen=True)
class Place:
    id: str
    name: str
    kind: str
    state: str
    district: str
    lat: float
    lon: float
    aliases: tuple[str, ...]
    source_id: str
    confidence: str


@dataclass(frozen=True)
class Edge:
    id: str
    from_id: str
    to_id: str
    mode: str
    service: str
    duration_min: int
    fare_inr: int
    distance_km: float
    frequency: str
    comfort: int
    reliability: int
    source: str
    confidence: str
    verified: bool
    note: str = ""


def _load_graph() -> tuple[dict[str, Place], list[Edge], dict[str, list[Edge]], dict[str, Any]]:
    if not GRAPH_PATH.exists():
        raise RuntimeError(
            f"Missing compiled route graph: {GRAPH_PATH}. "
            "Run: python scripts/build_route_graph.py"
        )

    payload = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise RuntimeError("Unsupported route graph schema_version")

    source_names = {
        source["id"]: source["name"] for source in payload.get("sources", [])
    }

    places: dict[str, Place] = {}
    for item in payload.get("places", []):
        places[item["id"]] = Place(
            id=item["id"],
            name=item["name"],
            kind=item["kind"],
            state=item["state"],
            district=item["district"],
            lat=item["lat"],
            lon=item["lon"],
            aliases=tuple(item["aliases"]),
            source_id=item["source_id"],
            confidence=item["confidence"],
        )

    edges: list[Edge] = []
    for item in payload.get("edges", []):
        edges.append(
            Edge(
                id=item["id"],
                from_id=item["from"],
                to_id=item["to"],
                mode=item["mode"],
                service=item["service"],
                duration_min=item["duration_min"],
                fare_inr=item["fare_inr"],
                distance_km=item["distance_km"],
                frequency=item["frequency"],
                comfort=item["comfort"],
                reliability=item["reliability"],
                source=source_names.get(item["source_id"], item["source_id"]),
                confidence=item["confidence"],
                verified=item["verified"],
                note=item.get("note", ""),
            )
        )

    if not places or not edges:
        raise RuntimeError("Compiled route graph is empty")

    adjacency: dict[str, list[Edge]] = {place_id: [] for place_id in places}
    for edge in edges:
        adjacency.setdefault(edge.from_id, []).append(edge)

    meta = {
        "generated_at": payload.get("generated_at"),
        "input_digest": payload.get("input_digest"),
        "counts": payload.get("counts", {}),
        "sources": payload.get("sources", []),
    }
    return places, edges, adjacency, meta


PLACES, EDGES, GRAPH, GRAPH_META = _load_graph()
