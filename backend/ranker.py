from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

from backend.route_sources import file_signature

FEATURES = [
    "duration_hours",
    "fare_log",
    "transfers",
    "comfort",
    "reliability",
    "data_confidence",
    "mode_count",
    "direct",
    "has_train",
    "has_bus",
    "has_auto",
    "has_cab",
    "has_walk",
    "pref_fast_duration",
    "pref_cheap_fare",
    "pref_few_transfers",
    "pref_comfort",
    "profile_family_comfort",
    "profile_senior_reliability",
    "profile_budget_fare",
]

CONFIDENCE_VALUES = {"low": 0.0, "medium": 1.0, "high": 2.0}
_RANKER_CACHE: dict[tuple[str, tuple[int, int]], dict[str, Any] | None] = {}


def ranker_path() -> Path:
    configured = os.environ.get("ABHIAI_RANKER_PATH")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[1] / "data" / "ranker" / "weights.json"


def ranker_enabled() -> bool:
    return os.environ.get("ABHIAI_RANKER_ENABLED", "0").lower() in {"1", "true", "yes", "on"}


def load_ranker(force: bool = False) -> dict[str, Any] | None:
    if not force and not ranker_enabled():
        return None
    path = ranker_path()
    if not path.exists():
        return None
    signature = file_signature(path)
    key = (str(path), signature) if signature is not None else None
    if not force and key is not None and key in _RANKER_CACHE:
        cached = _RANKER_CACHE[key]
        return dict(cached) if cached is not None else None

    result: dict[str, Any] | None = None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict):
        if payload.get("schema_version") == 1 and payload.get("features") == FEATURES:
            weights = payload.get("weights", [])
            mean = payload.get("mean") or [0.0] * len(FEATURES)
            std = payload.get("std") or [1.0] * len(FEATURES)
            if (
                len(weights) == len(FEATURES)
                and len(mean) == len(FEATURES)
                and len(std) == len(FEATURES)
                and all(
                    isinstance(value, (int, float)) and math.isfinite(value)
                    for value in (*weights, *mean)
                )
                and all(
                    isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                    for value in std
                )
            ):
                payload["mean"] = mean
                payload["std"] = std
                payload["weights"] = weights
                payload["path"] = str(path)
                result = payload
    if key is not None:
        _RANKER_CACHE[key] = result
    return dict(result) if result is not None else None


def ranker_status() -> dict[str, Any]:
    payload = load_ranker()
    path = ranker_path()
    return {
        "enabled": ranker_enabled(),
        "applied": payload is not None,
        "path": str(path),
        "exists": path.exists(),
        "trainedAt": payload.get("trainedAt") if payload else None,
        "feedbackCount": payload.get("feedbackCount") if payload else None,
        "metrics": payload.get("metrics") if payload else None,
    }


def route_features(route: dict, plan: dict, profile: str) -> dict[str, float]:
    duration = route["totalDurationMin"] / 60.0
    fare = math.log1p(route["totalFareInr"])
    transfers = float(route["transfers"])
    comfort = float(route["averageComfort"])
    reliability = float(route["averageReliability"])
    modes = set(route["modes"])
    preference = plan.get("preference", "fastest")
    return {
        "duration_hours": duration,
        "fare_log": fare,
        "transfers": transfers,
        "comfort": comfort,
        "reliability": reliability,
        "data_confidence": CONFIDENCE_VALUES.get(route.get("dataConfidence", "low"), 0.0),
        "mode_count": float(len(modes)),
        "direct": 1.0 if transfers == 0 else 0.0,
        "has_train": 1.0 if "train" in modes else 0.0,
        "has_bus": 1.0 if "bus" in modes else 0.0,
        "has_auto": 1.0 if "auto" in modes else 0.0,
        "has_cab": 1.0 if "cab" in modes else 0.0,
        "has_walk": 1.0 if "walk" in modes else 0.0,
        "pref_fast_duration": -duration if preference == "fastest" else 0.0,
        "pref_cheap_fare": -fare if preference == "cheapest" else 0.0,
        "pref_few_transfers": -transfers if preference == "least_transfers" else 0.0,
        "pref_comfort": comfort if preference == "comfortable" else 0.0,
        "profile_family_comfort": comfort if profile == "family" else 0.0,
        "profile_senior_reliability": reliability if profile == "senior" else 0.0,
        "profile_budget_fare": -fare if profile == "budget" else 0.0,
    }


def feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0)) for name in FEATURES]


def normalise_vector(values: Iterable[float], payload: dict[str, Any]) -> list[float]:
    mean = payload.get("mean") or [0.0] * len(FEATURES)
    std = payload.get("std") or [1.0] * len(FEATURES)
    return [(value - mean[index]) / std[index] for index, value in enumerate(values)]


def score_features(features: dict[str, float], payload: dict[str, Any]) -> float:
    values = normalise_vector(feature_vector(features), payload)
    return sum(value * weight for value, weight in zip(values, payload["weights"]))


def save_weights(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
