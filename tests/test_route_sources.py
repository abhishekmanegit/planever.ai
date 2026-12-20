from __future__ import annotations

import json
import time
from urllib.error import HTTPError

from backend.route_sources import (
    check_source,
    refresh_source_checks,
    summarise_status,
)

TRACKED_URL = "https://www.openstreetmap.org/copyright"


def test_check_source_marks_offline_source_not_checkable() -> None:
    def unexpected_fetch(url, method, timeout):
        raise AssertionError("offline sources must not make network requests")

    result = check_source(
        {"id": "estimate", "name": "Estimate", "url": None, "check_mode": "none"},
        fetch=unexpected_fetch,
    )
    assert result["state"] == "not_checkable"


def test_check_source_marks_restricted_source_blocked() -> None:
    def fetch(url, method, timeout):
        raise HTTPError(url, 403, "Forbidden", {}, None)

    result = check_source(
        {
            "id": "osm",
            "name": "OpenStreetMap contributors",
            "url": TRACKED_URL,
            "check_mode": "http_head_get",
        },
        fetch=fetch,
    )
    assert result["state"] == "blocked"
    assert result["httpStatus"] == 403


def test_check_source_falls_back_to_get() -> None:
    calls: list[str] = []

    def fetch(url, method, timeout):
        calls.append(method)
        if method == "HEAD":
            return 405, {}
        return 200, {}

    result = check_source(
        {
            "id": "osm",
            "name": "OpenStreetMap contributors",
            "url": TRACKED_URL,
            "check_mode": "http_head_get",
        },
        fetch=fetch,
    )
    assert result["state"] == "ok"
    assert result["httpStatus"] == 200
    assert calls == ["HEAD", "GET"]


def test_summarise_status_marks_stale_sources() -> None:
    status = {
        "checkedAt": "2026-01-01T00:00:00+00:00",
        "results": {
            "osm": {
                "state": "ok",
                "checkedAt": "2025-01-01T00:00:00+00:00",
                "checkedAtEpoch": time.time() - 200 * 86400,
                "httpStatus": 200,
                "message": "Source URL is reachable.",
            },
            "wikidata": {
                "state": "ok",
                "checkedAtEpoch": time.time(),
                "httpStatus": 200,
                "message": "Source URL is reachable.",
            },
            "public_timetable": {
                "state": "ok",
                "checkedAtEpoch": time.time(),
                "httpStatus": 200,
                "message": "Source URL is reachable.",
            },
            "curated_estimate": {
                "state": "not_checkable",
                "checkedAtEpoch": time.time(),
                "message": "Estimate or offline source.",
            },
        },
    }
    summary = summarise_status(status)
    by_id = {source["id"]: source for source in summary["sources"]}
    assert by_id["osm"]["state"] == "stale"
    assert by_id["curated_estimate"]["state"] == "not_checkable"
    assert summary["overall"] == "attention"
    assert "osm" in summary["attention"]


def test_refresh_source_checks_writes_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ABHIAI_ROUTE_SOURCES_STATUS", str(tmp_path / "status.json"))

    summary = refresh_source_checks(fetch=lambda url, method, timeout: (200, {}))
    payload = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))

    assert summary["overall"] == "fresh"
    assert set(payload["results"]) == {
        "osm",
        "wikidata",
        "public_timetable",
        "curated_estimate",
    }
