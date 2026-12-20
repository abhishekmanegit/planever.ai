from __future__ import annotations

import json

from backend.ranker import FEATURES, feature_vector, load_ranker, route_features, score_features


def test_route_features_are_stable() -> None:
    route = {
        "totalDurationMin": 300,
        "totalFareInr": 445,
        "transfers": 0,
        "averageComfort": 3.0,
        "averageReliability": 4.0,
        "dataConfidence": "high",
        "modes": ["train"],
    }
    features = route_features(route, {"preference": "fastest"}, "regular")
    assert set(features) == set(FEATURES)
    assert features["duration_hours"] == 5.0
    assert features["direct"] == 1.0
    assert features["has_train"] == 1.0
    assert features["pref_fast_duration"] == -5.0
    assert len(feature_vector(features)) == len(FEATURES)


def test_ranker_rejects_non_object_payload(tmp_path, monkeypatch) -> None:
    path = tmp_path / "list_weights.json"
    path.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("ABHIAI_RANKER_PATH", str(path))
    monkeypatch.setenv("ABHIAI_RANKER_ENABLED", "1")
    assert load_ranker() is None


def test_ranker_rejects_zero_std(tmp_path, monkeypatch) -> None:
    path = tmp_path / "bad_weights.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": FEATURES,
                "mean": [0.0] * len(FEATURES),
                "std": [0.0] * len(FEATURES),
                "weights": [0.0] * len(FEATURES),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ABHIAI_RANKER_PATH", str(path))
    monkeypatch.setenv("ABHIAI_RANKER_ENABLED", "1")
    assert load_ranker() is None


def test_ranker_loads_only_when_enabled(tmp_path, monkeypatch) -> None:
    path = tmp_path / "weights.json"
    weights = [0.0] * len(FEATURES)
    weights[0] = 0.5
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": FEATURES,
                "mean": [0.0] * len(FEATURES),
                "std": [1.0] * len(FEATURES),
                "weights": weights,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ABHIAI_RANKER_PATH", str(path))
    monkeypatch.delenv("ABHIAI_RANKER_ENABLED", raising=False)
    assert load_ranker() is None

    monkeypatch.setenv("ABHIAI_RANKER_ENABLED", "1")
    payload = load_ranker()
    assert payload is not None
    features = {name: 0.0 for name in FEATURES}
    features["duration_hours"] = 2.0
    assert score_features(features, payload) == 1.0
