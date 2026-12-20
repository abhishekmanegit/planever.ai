from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from backend.route_graph import EDGES
from backend.route_overlays import RouteOverlayStore, make_template, parse_overlay
from backend.route_sources import load_registry

SOURCE_ID = "curated_estimate"


def _source() -> dict:
    return next(source for source in load_registry()["sources"] if source["id"] == SOURCE_ID)


def _edge_id() -> str:
    name = _source()["name"]
    return next(edge.id for edge in EDGES if edge.source == name)


def _write_overlay(path, *, exported_at=None, records=None, **overrides) -> None:
    source = _source()
    payload = {
        "schema_version": 1,
        "template": False,
        "sourceId": source["id"],
        "license": source["license"],
        "redistributable": source["redistributable"],
        "exportedAt": exported_at or datetime.now(timezone.utc).isoformat(),
        "records": records
        or [
            {
                "edgeId": _edge_id(),
                "durationMin": 315,
                "fareInr": 520,
                "frequency": "daily",
                "note": "Local licensed export.",
            }
        ],
    }
    payload.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_parse_overlay_applies_fresh_licensed_export(tmp_path) -> None:
    path = tmp_path / "fresh.json"
    _write_overlay(path)
    source = _source()
    summary, updates = parse_overlay(path, {edge.id for edge in EDGES}, {source["id"]: source})
    assert summary["state"] == "applied"
    assert summary["appliedCount"] == 1
    assert updates[_edge_id()]["fareInr"] == 520


def test_parse_overlay_rejects_stale_export(tmp_path) -> None:
    path = tmp_path / "stale.json"
    old = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
    _write_overlay(path, exported_at=old)
    source = dict(_source(), freshness_days=30)
    summary, updates = parse_overlay(path, {edge.id for edge in EDGES}, {source["id"]: source})
    assert summary["state"] == "stale"
    assert updates == {}


def test_parse_overlay_rejects_license_mismatch(tmp_path) -> None:
    path = tmp_path / "mismatch.json"
    _write_overlay(path, license="CC0")
    source = _source()
    summary, updates = parse_overlay(path, {edge.id for edge in EDGES}, {source["id"]: source})
    assert summary["state"] == "invalid"
    assert any("license" in error for error in summary["errors"])
    assert updates == {}


def test_route_overlay_store_load(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ABHIAI_ROUTE_OVERLAY_DIR", str(tmp_path))
    _write_overlay(tmp_path / "export.json")
    summary, updates = RouteOverlayStore().load()
    assert summary["overall"] == "active"
    assert summary["activeRecords"] == 1
    assert len(updates) == 1


def test_parse_overlay_rejects_cross_source_edge(tmp_path) -> None:
    public_source = next(
        item for item in load_registry()["sources"] if item["id"] == "public_timetable"
    )
    public_edge = next(edge.id for edge in EDGES if edge.source == public_source["name"])
    path = tmp_path / "cross-source.json"
    _write_overlay(path, records=[{"edgeId": public_edge, "fareInr": 520}])
    source = _source()
    summary, updates = parse_overlay(path, {edge.id for edge in EDGES}, {source["id"]: source})
    assert summary["state"] == "invalid"
    assert any("does not belong" in error for error in summary["errors"])
    assert updates == {}


def test_parse_overlay_rejects_reference_only_source(tmp_path) -> None:
    path = tmp_path / "reference.json"
    source = next(item for item in load_registry()["sources"] if item["id"] == "public_timetable")
    payload = {
        "schema_version": 1,
        "template": False,
        "sourceId": source["id"],
        "license": source["license"],
        "redistributable": source["redistributable"],
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "records": [{"edgeId": _edge_id(), "fareInr": 520}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    summary, updates = parse_overlay(path, {edge.id for edge in EDGES}, {source["id"]: source})
    assert summary["state"] == "invalid"
    assert any("reference-only" in error for error in summary["errors"])
    assert updates == {}


def test_make_template_is_not_applied(tmp_path) -> None:
    path = make_template(SOURCE_ID, tmp_path / "template.json", limit=3)
    source = _source()
    summary, updates = parse_overlay(path, {edge.id for edge in EDGES}, {source["id"]: source})
    assert summary["state"] == "template"
    assert updates == {}
