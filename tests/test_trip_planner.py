from __future__ import annotations

import pytest

import backend.trip_planner as planner
from backend.route_graph import EDGES, GRAPH_META
from backend.trip_planner import plan_trip, resolve_place


def test_resolve_place_handles_aliases() -> None:
    assert resolve_place("hatkangale railway station") == "hatkanagale"
    assert resolve_place("TPTY") == "tirupati"
    assert resolve_place("tirumala temple") == "tirupati_temple"
    assert resolve_place("nowhere unknown") is None


def test_plan_trip_returns_multiple_alternatives() -> None:
    data = plan_trip("Hatkangale", "Tirupati", "fastest")
    assert data["origin"]["name"] == "Hatkanagale"
    assert data["destination"]["name"] == "Tirupati"
    assert 3 <= len(data["alternatives"]) <= 4
    for route in data["alternatives"]:
        assert route["legs"]
        assert route["totalDurationMin"] > 0
        assert route["totalFareInr"] >= 0
        assert route["summary"]
        assert route["highlights"]
        assert route["warnings"]
    assert len(data["bestFor"]) == 4
    assert data["graphMeta"]["counts"]["places"] >= 40
    assert data["graphMeta"]["counts"]["compiled_edges"] >= 150
    assert data["graphMeta"]["inputDigest"]
    for route in data["alternatives"]:
        assert route["dataConfidence"] in {"high", "medium", "low"}
        assert route["provenance"]


def test_plan_trip_cheapest_prefers_direct_train() -> None:
    data = plan_trip("Hatkangale", "Tirupati", "cheapest")
    assert data["alternatives"][0]["transfers"] == 0
    assert data["alternatives"][0]["totalFareInr"] == 445
    assert data["bestFor"]["cheapest"] == data["alternatives"][0]["id"]


def test_plan_trip_includes_last_mile_to_temple() -> None:
    data = plan_trip("Renigunta", "Tirumala Temple", "fastest")
    assert data["destination"]["id"] == "tirupati_temple"
    assert any(leg["to"] == "Tirumala Venkateswara Temple" for route in data["alternatives"] for leg in route["legs"])


def test_plan_trip_rejects_unknown_and_same_places() -> None:
    with pytest.raises(ValueError, match="Could not understand origin"):
        plan_trip("unknown place", "Tirupati")
    with pytest.raises(ValueError, match="different"):
        plan_trip("Hatkangale", "htk")


def test_plan_trip_accepts_smart_query_without_structured_places() -> None:
    data = plan_trip(query="cheapest family route from Hatkangale to Tirupati avoiding buses")
    assert data["origin"]["id"] == "hatkanagale"
    assert data["destination"]["id"] == "tirupati"
    assert data["preference"] == "cheapest"
    assert data["filters"]["travelerProfile"] == "family"
    assert data["filters"]["avoidModes"] == ["bus"]
    assert all("bus" not in route["modes"] for route in data["alternatives"])
    assert data["alternatives"][0]["rankReasons"]


def test_plan_trip_honours_via_and_required_mode() -> None:
    data = plan_trip(query="fast route from Pune to Tirupati via Miraj and Hubballi by train")
    for route in data["alternatives"]:
        places = {leg["from"] for leg in route["legs"]} | {leg["to"] for leg in route["legs"]}
        assert "Miraj Junction" in places
        assert "Hubballi" in places
        assert "train" in route["modes"]
    assert any("requested stop" in reason for reason in data["alternatives"][0]["rankReasons"])


def test_plan_trip_honours_structured_filters() -> None:
    data = plan_trip("Hatkangale", "Tirupati", "fastest", avoid_modes=["bus"])
    assert all("bus" not in route["modes"] for route in data["alternatives"])

    senior = plan_trip("Hatkangale", "Tirupati", traveler_profile="senior")
    assert senior["filters"]["travelerProfile"] == "senior"
    assert any("Senior profile" in reason for reason in senior["alternatives"][0]["rankReasons"])


def test_plan_trip_rejects_unknown_filters() -> None:
    with pytest.raises(ValueError, match="Unknown avoid mode"):
        plan_trip("Hatkangale", "Tirupati", avoid_modes=["rocket"])
    with pytest.raises(ValueError, match="Unknown traveler profile"):
        plan_trip("Hatkangale", "Tirupati", traveler_profile="astronaut")


def test_ranker_delta_is_clipped(monkeypatch) -> None:
    monkeypatch.setattr(planner, "load_ranker", lambda: {"schema_version": 1})
    monkeypatch.setattr(planner, "score_features", lambda features, ranker: 9.0)
    data = planner.plan_trip("Hatkangale", "Tirupati", "fastest")
    assert all(route["learnedDelta"] == 1.5 for route in data["alternatives"])


def test_plan_trip_surfaces_stale_source_checks(monkeypatch) -> None:
    summary = {
        "overall": "attention",
        "sources": [
            {
                "id": "public_timetable",
                "name": "Public train timetable pages",
                "state": "stale",
                "checkedAt": "2025-01-01T00:00:00+00:00",
                "checkAgeDays": 300,
                "httpStatus": 200,
                "message": "Last successful check is 300 days old.",
            }
        ],
    }

    class FakeStore:
        def summary(self):
            return summary

    monkeypatch.setattr(planner, "RouteSourceStatusStore", FakeStore)
    data = planner.plan_trip("Hatkangale", "Tirupati", "fastest")

    assert data["sourceChecks"] == summary
    checked_routes = [route for route in data["alternatives"] if route["sourceFreshness"]["legsChecked"]]
    assert checked_routes
    assert all(route["sourceFreshness"]["state"] == "attention" for route in checked_routes)
    assert any("Source freshness" in warning for route in checked_routes for warning in route["warnings"])
    checked_legs = [
        leg for route in checked_routes for leg in route["legs"] if leg.get("sourceCheck")
    ]
    assert checked_legs
    assert all(leg["sourceCheck"]["state"] == "stale" for leg in checked_legs)


def test_plan_trip_applies_active_overlays(monkeypatch) -> None:
    baseline = planner.plan_trip("Hatkangale", "Tirupati", "fastest")
    leg = baseline["alternatives"][0]["legs"][0]
    source_id = next(
        source["id"]
        for source in GRAPH_META["sources"]
        if source["name"] == leg["source"]
    )
    update = {
        "edgeId": leg["edgeId"],
        "sourceId": source_id,
        "sourceName": leg["source"],
        "durationMin": leg["durationMin"] - leg["waitMin"] + 45,
        "fareInr": leg["fareInr"] + 25,
        "confidence": "low",
        "exportedEpoch": 1,
    }

    class FakeStore:
        def load(self):
            return (
                {"overall": "active", "files": [], "activeRecords": 1},
                {leg["edgeId"]: update},
            )

    monkeypatch.setattr(planner, "RouteOverlayStore", FakeStore)
    data = planner.plan_trip("Hatkangale", "Tirupati", "fastest")
    adjusted = [
        route_leg
        for route in data["alternatives"]
        for route_leg in route["legs"]
        if route_leg.get("edgeId") == leg["edgeId"]
    ]
    assert data["overlays"]["overall"] == "active"
    assert adjusted
    assert all(route_leg["overlayApplied"] for route_leg in adjusted)
    assert adjusted[0]["durationMin"] == leg["durationMin"] + 45
    assert adjusted[0]["fareInr"] == leg["fareInr"] + 25
    assert adjusted[0]["dataConfidence"] == "low"
    affected_routes = [
        route for route in data["alternatives"] if any(item.get("edgeId") == leg["edgeId"] for item in route["legs"])
    ]
    assert all(route["dataConfidence"] == "low" for route in affected_routes)
    assert all(
        "Backed by the strongest available data" not in route["highlights"]
        for route in affected_routes
    )


def test_plan_trip_warns_about_ignored_overlay_attention(monkeypatch) -> None:
    class FakeStore:
        def load(self):
            return ({"overall": "attention", "files": []}, {})

    monkeypatch.setattr(planner, "RouteOverlayStore", FakeStore)
    data = planner.plan_trip("Hatkangale", "Tirupati", "fastest")
    assert all(
        any("local route export is stale or invalid" in warning for warning in route["warnings"])
        for route in data["alternatives"]
    )


def test_repeated_plans_reuse_cached_paths() -> None:
    planner._cached_paths.cache_clear()
    first = plan_trip("Hatkangale", "Tirupati", "fastest")
    hits_after_first = planner._cached_paths.cache_info().hits
    second = plan_trip("Hatkangale", "Tirupati", "fastest")
    assert planner._cached_paths.cache_info().hits > hits_after_first
    assert [route["id"] for route in first["alternatives"]] == [
        route["id"] for route in second["alternatives"]
    ]
