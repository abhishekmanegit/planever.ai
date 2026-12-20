from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from model.paths import runtime_root
from backend.route_graph import EDGES, PLACES
from backend.route_sources import SOURCES_PATH, file_signature, load_registry

MUTABLE_FIELDS = {"durationMin", "fareInr", "frequency", "confidence", "note"}
CONFIDENCES = {"low", "medium", "high"}
_OVERLAY_CACHE: dict[
    tuple[str, tuple[tuple[str, int, int], ...], Optional[tuple[int, int]]],
    tuple[dict[str, Any], dict[str, dict[str, Any]]],
] = {}


def overlay_dir(path: Optional[str | Path] = None) -> Path:
    if path:
        return Path(path).expanduser()
    configured = os.environ.get("ABHIAI_ROUTE_OVERLAY_DIR")
    if configured:
        return Path(configured).expanduser()
    return runtime_root() / "route_sources" / "overlays"


def _parse_exported_at(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _validate_records(
    records: Any,
    allowed_edge_ids: set[str],
    edge_sources: dict[str, str] | None = None,
    source_name: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    if not isinstance(records, list):
        return [], ["records must be a list"]
    if len(records) > 5000:
        return [], ["records exceeds the 5000-record limit"]
    validated: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        label = f"records[{index}]"
        if not isinstance(record, dict):
            errors.append(f"{label} must be an object")
            continue
        edge_id = record.get("edgeId")
        if not isinstance(edge_id, str) or edge_id not in allowed_edge_ids:
            errors.append(f"{label}.edgeId is unknown")
            continue
        if edge_sources is not None and source_name is not None:
            if edge_sources.get(edge_id) != source_name:
                errors.append(f"{label}.edgeId does not belong to the declared source")
                continue
        update: dict[str, Any] = {"edgeId": edge_id}
        provided = MUTABLE_FIELDS & set(record)
        if not provided:
            errors.append(f"{label} has no mutable fields")
            continue
        duration = record.get("durationMin")
        if "durationMin" in provided:
            if isinstance(duration, bool) or not isinstance(duration, int) or not 1 <= duration <= 10080:
                errors.append(f"{label}.durationMin must be an integer from 1 to 10080")
            else:
                update["durationMin"] = duration
        fare = record.get("fareInr")
        if "fareInr" in provided:
            if isinstance(fare, bool) or not isinstance(fare, int) or not 0 <= fare <= 100000:
                errors.append(f"{label}.fareInr must be an integer from 0 to 100000")
            else:
                update["fareInr"] = fare
        frequency = record.get("frequency")
        if "frequency" in provided:
            if not isinstance(frequency, str) or not 1 <= len(frequency) <= 80:
                errors.append(f"{label}.frequency must be a string up to 80 characters")
            else:
                update["frequency"] = frequency
        confidence = record.get("confidence")
        if "confidence" in provided:
            if confidence not in CONFIDENCES:
                errors.append(f"{label}.confidence must be low, medium, or high")
            else:
                update["confidence"] = confidence
        note = record.get("note")
        if "note" in provided:
            if not isinstance(note, str) or len(note) > 300:
                errors.append(f"{label}.note must be a string up to 300 characters")
            else:
                update["note"] = note
        validated.append(update)
    return validated, errors


def parse_overlay(
    path: Path,
    allowed_edge_ids: set[str],
    sources_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    public: dict[str, Any] = {
        "file": path.name,
        "sourceId": None,
        "sourceName": None,
        "license": None,
        "exportedAt": None,
        "ageDays": None,
        "freshnessDays": None,
        "state": "invalid",
        "recordCount": 0,
        "appliedCount": 0,
        "errors": [],
    }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        public["errors"] = [f"unreadable file: {type(exc).__name__}"]
        return public, {}
    if not isinstance(payload, dict):
        public["errors"] = ["overlay must be a JSON object"]
        return public, {}

    errors: list[str] = []
    if payload.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    source_id = payload.get("sourceId")
    source = sources_by_id.get(source_id) if isinstance(source_id, str) else None
    if not source:
        errors.append("sourceId is not in the route source registry")
    public["sourceId"] = source_id
    public["sourceName"] = source.get("name") if source else None
    declared_license = payload.get("license")
    public["license"] = declared_license
    if source and declared_license != source.get("license"):
        errors.append("license does not match the route source registry")
    declared_redistributable = payload.get("redistributable")
    if source and declared_redistributable != source.get("redistributable"):
        errors.append("redistributable does not match the route source registry")
    if source and not source.get("redistributable"):
        errors.append("source is reference-only and cannot be used for local overlays")

    exported_at = _parse_exported_at(payload.get("exportedAt"))
    public["exportedAt"] = payload.get("exportedAt")
    if not exported_at:
        errors.append("exportedAt must be an ISO timestamp")
    age_days: Optional[float] = None
    if exported_at:
        age_days = round(max(0.0, time.time() - exported_at.timestamp()) / 86400.0, 1)
    public["ageDays"] = age_days
    freshness_days = source.get("freshness_days") if source else None
    public["freshnessDays"] = freshness_days
    stale = False
    if (
        exported_at
        and isinstance(freshness_days, (int, float))
        and freshness_days > 0
        and age_days is not None
        and age_days > float(freshness_days)
    ):
        stale = True

    edge_sources = {edge.id: edge.source for edge in EDGES}
    records, record_errors = _validate_records(
        payload.get("records"),
        allowed_edge_ids,
        edge_sources,
        source.get("name") if source else None,
    )
    errors.extend(record_errors)
    public["recordCount"] = len(records) if isinstance(payload.get("records"), list) else 0
    if payload.get("template") is True:
        public["state"] = "template"
        public["errors"] = errors
        return public, {}
    if not payload.get("records"):
        public["state"] = "empty"
        public["errors"] = errors
        return public, {}
    if errors:
        public["errors"] = errors
        return public, {}
    if stale:
        public["state"] = "stale"
        public["errors"] = ["export is older than the source freshness limit"]
        return public, {}

    exported_stamp = exported_at.isoformat() if exported_at else ""
    updates = {
        record["edgeId"]: {
            **record,
            "sourceId": source_id,
            "sourceName": source.get("name"),
            "license": declared_license,
            "exportedAt": exported_stamp,
            "exportedEpoch": exported_at.timestamp() if exported_at else 0.0,
        }
        for record in records
    }
    public["state"] = "applied"
    public["appliedCount"] = len(updates)
    return public, updates


class RouteOverlayStore:
    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = overlay_dir(path)

    def load(self) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        overlay_files = sorted(self.path.glob("*.json")) if self.path.exists() else []
        signatures = tuple(
            (
                path.name,
                *(file_signature(path) or (-1, -1)),
            )
            for path in overlay_files
        )
        key = (str(self.path), signatures, file_signature(SOURCES_PATH))
        cached = _OVERLAY_CACHE.get(key)
        if cached is not None:
            return cached

        sources_by_id = {source["id"]: source for source in load_registry().get("sources", [])}
        allowed_edge_ids = {edge.id for edge in EDGES}
        files: list[dict[str, Any]] = []
        updates: dict[str, dict[str, Any]] = {}
        for path in overlay_files:
            public, file_updates = parse_overlay(path, allowed_edge_ids, sources_by_id)
            files.append(public)
            if public["state"] != "applied":
                continue
            for edge_id, update in file_updates.items():
                current = updates.get(edge_id)
                if not current or update["exportedEpoch"] > current["exportedEpoch"]:
                    updates[edge_id] = update

        attention = [
            item["file"]
            for item in files
            if item["state"] in {"invalid", "stale"}
        ]
        active = [item for item in files if item["state"] == "applied"]
        if attention:
            overall = "attention"
        elif active:
            overall = "active"
        else:
            overall = "none"
        summary = {
            "schemaVersion": 1,
            "directory": str(self.path),
            "overall": overall,
            "files": files,
            "attention": attention,
            "activeFiles": len(active),
            "activeRecords": len(updates),
            "note": (
                "Overlays are local licensed exports only. They change indicative "
                "graph values and still require confirmation before travel."
            ),
        }
        result = (summary, updates)
        _OVERLAY_CACHE[key] = result
        return result

    def status(self) -> dict[str, Any]:
        return self.load()[0]


def make_template(
    source_id: str,
    out: Path,
    limit: int = 5,
) -> Path:
    registry = load_registry()
    source = next(
        (item for item in registry.get("sources", []) if item.get("id") == source_id),
        None,
    )
    if not source:
        raise ValueError(f"Unknown source id: {source_id}")
    records: list[dict[str, Any]] = []
    for edge in EDGES:
        if edge.source != source.get("name"):
            continue
        records.append(
            {
                "edgeId": edge.id,
                "from": PLACES[edge.from_id].name,
                "to": PLACES[edge.to_id].name,
                "mode": edge.mode,
                "service": edge.service,
                "durationMin": edge.duration_min,
                "fareInr": edge.fare_inr,
                "frequency": edge.frequency,
                "note": "",
            }
        )
        if len(records) >= limit:
            break
    payload = {
        "schema_version": 1,
        "template": True,
        "sourceId": source_id,
        "license": source.get("license"),
        "redistributable": source.get("redistributable"),
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out
