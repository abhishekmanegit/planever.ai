from __future__ import annotations

from backend.route_graph import GRAPH, GRAPH_META, PLACES
from backend.trip_planner import resolve_place


def test_route_graph_counts_and_provenance() -> None:
    counts = GRAPH_META["counts"]
    assert counts["places"] >= 40
    assert counts["source_edges"] >= 80
    assert counts["compiled_edges"] >= 150
    assert counts["sources"] >= 4
    sources = {source["id"] for source in GRAPH_META["sources"]}
    assert {"osm", "wikidata", "public_timetable", "curated_estimate"} <= sources
    assert all(source["license"] for source in GRAPH_META["sources"])
    assert all("check_mode" in source for source in GRAPH_META["sources"])
    assert all("freshness_days" in source for source in GRAPH_META["sources"])


def test_route_graph_edges_reference_known_places() -> None:
    for edges in GRAPH.values():
        for edge in edges:
            assert edge.from_id in PLACES
            assert edge.to_id in PLACES
            assert edge.duration_min > 0
            assert edge.distance_km > 0
            assert edge.source


def test_expanded_place_aliases_resolve() -> None:
    assert resolve_place("Bangalore") == "bengaluru"
    assert resolve_place("Gulbarga") == "kalaburagi"
    assert resolve_place("Chennai Central") == "chennai"
    assert resolve_place("Tirumala") == "tirupati_temple"
