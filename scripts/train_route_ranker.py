from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ranker import FEATURES, feature_vector, ranker_path, route_features, save_weights
from backend.route_feedback import RouteFeedbackStore
from backend.trip_planner import plan_trip

DEMO_ROUTES = [
    ("hatkanagale", "tirupati"),
    ("hatkanagale", "tirumala_temple"),
    ("pune", "tirupati"),
    ("mumbai", "tirumala_temple"),
    ("bengaluru", "tirupati"),
    ("chennai", "tirupati_temple"),
    ("nagpur", "hyderabad"),
    ("kolhapur", "bengaluru"),
    ("surat", "tirupati"),
    ("aurangabad", "chennai"),
]

PROFILES = ["regular", "family", "senior", "budget"]
PREFERENCES = ["fastest", "cheapest", "least_transfers", "comfortable"]


def _pair_from_feedback(record: dict) -> list[tuple[dict, dict]]:
    alternatives = record.get("alternatives", [])
    selected_id = record.get("selectedRouteId")
    selected = next((item for item in alternatives if item.get("id") == selected_id), None)
    others = [item for item in alternatives if item.get("id") != selected_id]
    rating = int(record.get("rating", 0) or 0)
    outcome = record.get("outcome", "unknown")
    pairs: list[tuple[dict, dict]] = []

    if selected and (rating >= 4 or outcome == "completed"):
        pairs.extend((selected, item) for item in others if item.get("features"))
    elif selected and (rating <= 2 or outcome == "failed"):
        pairs.extend((item, selected) for item in others if item.get("features"))
    return pairs


def _load_feedback_pairs(limit: int) -> list[tuple[dict, dict]]:
    store = RouteFeedbackStore()
    pairs: list[tuple[dict, dict]] = []
    for record in store.iter_records():
        pairs.extend(_pair_from_feedback(record))
        if len(pairs) >= limit:
            break
    return pairs[:limit]


def _preferred_route(routes: list[dict], preference: str, profile: str) -> dict | None:
    if profile in {"senior", "family"}:
        return max(
            routes,
            key=lambda route: (
                route["averageComfort"] * 2
                + route["averageReliability"]
                - route["transfers"] * 2
                - route["totalDurationMin"] / 240
            ),
        )
    if profile == "budget" or preference == "cheapest":
        return min(routes, key=lambda route: route["totalFareInr"])
    if preference == "least_transfers":
        return min(routes, key=lambda route: (route["transfers"], route["totalDurationMin"]))
    if preference == "comfortable":
        return max(routes, key=lambda route: route["averageComfort"])
    return min(routes, key=lambda route: route["totalDurationMin"])


def _load_demo_pairs(limit: int) -> list[tuple[dict, dict]]:
    pairs: list[tuple[dict, dict]] = []
    for origin, destination in DEMO_ROUTES:
        for preference in PREFERENCES:
            for profile in PROFILES:
                plan = plan_trip(
                    origin,
                    destination,
                    preference,
                    limit=6,
                    traveler_profile=profile,
                )
                routes = plan["alternatives"]
                preferred = _preferred_route(routes, preference, profile)
                if not preferred:
                    continue
                for route in routes:
                    if route["id"] == preferred["id"]:
                        continue
                    positive = {
                        "features": route_features(preferred, plan, profile),
                    }
                    negative = {
                        "features": route_features(route, plan, profile),
                    }
                    pairs.append((positive, negative))
                    if len(pairs) >= limit:
                        return pairs
    return pairs


def _train(pairs: list[tuple[dict, dict]], epochs: int, learning_rate: float) -> tuple[np.ndarray, dict, dict]:
    positive = np.array([feature_vector(item[0]["features"]) for item in pairs], dtype=float)
    negative = np.array([feature_vector(item[1]["features"]) for item in pairs], dtype=float)
    all_vectors = np.vstack((positive, negative))
    mean = all_vectors.mean(axis=0)
    std = all_vectors.std(axis=0)
    std[std < 1e-6] = 1.0

    differences = (positive - negative) / std
    rng = np.random.default_rng(7)
    indices = rng.permutation(len(pairs))
    split = max(1, int(len(indices) * 0.85))
    train_x, val_x = differences[indices[:split]], differences[indices[split:]]
    weights = np.zeros(len(FEATURES), dtype=float)

    for _ in range(epochs):
        scores = np.clip(train_x @ weights, -20, 20)
        probabilities = 1.0 / (1.0 + np.exp(-scores))
        gradient = train_x.T @ (probabilities - 1.0) / len(train_x)
        gradient += 0.01 * weights
        weights -= learning_rate * gradient

    train_accuracy = float(np.mean((train_x @ weights) > 0))
    val_accuracy = float(np.mean((val_x @ weights) > 0)) if len(val_x) else 0.0
    metrics = {
        "pairs": len(pairs),
        "trainPairs": len(train_x),
        "valPairs": len(val_x),
        "pairwiseTrainAccuracy": round(train_accuracy, 4),
        "pairwiseValAccuracy": round(val_accuracy, 4),
        "epochs": epochs,
        "learningRate": learning_rate,
    }
    return weights, mean, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the local route ranker")
    parser.add_argument("--max-pairs", type=int, default=1200)
    parser.add_argument("--demo-pairs", type=int, default=900)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    feedback_pairs = _load_feedback_pairs(args.max_pairs)
    demo_pairs = _load_demo_pairs(max(0, args.max_pairs - len(feedback_pairs)))[: args.demo_pairs]
    pairs = (feedback_pairs + demo_pairs)[: args.max_pairs]
    if len(pairs) < 10:
        raise SystemExit("Not enough route pairs to train the ranker")

    weights, mean, metrics = _train(pairs, args.epochs, args.learning_rate)
    all_vectors = np.vstack(
        (
            np.array([feature_vector(item[0]["features"]) for item in pairs]),
            np.array([feature_vector(item[1]["features"]) for item in pairs]),
        )
    )
    std = all_vectors.std(axis=0)
    std[std < 1e-6] = 1.0
    store = RouteFeedbackStore()
    feedback_count = sum(1 for _ in store.iter_records())

    payload = {
        "schema_version": 1,
        "trainedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "features": FEATURES,
        "mean": [float(value) for value in mean],
        "std": [float(value) for value in std],
        "weights": [float(value) for value in weights],
        "feedbackCount": feedback_count,
        "demoPairCount": len(demo_pairs),
        "metrics": metrics,
        "notes": "Locally trained pairwise ranker; starts from graph/policy demonstrations until real feedback accumulates.",
    }
    output = args.out or ranker_path()
    save_weights(output, payload)
    print(f"Wrote {output}: {metrics}")


if __name__ == "__main__":
    main()
