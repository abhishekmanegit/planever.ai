from __future__ import annotations

from backend.route_feedback import RouteFeedbackStore


def test_route_feedback_store_appends_and_returns_stats(tmp_path) -> None:
    store = RouteFeedbackStore(tmp_path / "routes.jsonl")
    first = store.log(
        {
            "selectedRouteId": "route-a",
            "rating": 5,
            "outcome": "completed",
        }
    )
    store.log(
        {
            "selectedRouteId": "route-b",
            "rating": 2,
            "outcome": "failed",
        }
    )

    records = list(store.iter_records())
    stats = store.stats()
    assert len(records) == 2
    assert records[0]["id"] == first["id"]
    assert stats["total"] == 2
    assert stats["byOutcome"] == {"completed": 1, "failed": 1}
    assert stats["byRating"] == {"5": 1, "2": 1}
    assert stats["lastTimestamp"] is not None
    assert records[0]["id"].startswith("fb-")
    assert records[0]["id"] != records[1]["id"]
