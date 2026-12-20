from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from model.paths import runtime_root

SOURCES_PATH = Path(__file__).resolve().parents[1] / "data" / "routes" / "sources.json"
USER_AGENT = "AbhiAI-route-source-check/1.0"
ATTENTION_STATES = {"stale", "unreachable", "blocked", "unknown"}
FALLBACK_GET_STATUSES = {401, 403, 405, 501}
_REGISTRY_CACHE: dict[tuple[int, int], dict[str, Any]] = {}
_STATUS_CACHE: dict[tuple[str, Optional[tuple[int, int]]], dict[str, Any]] = {}


def file_signature(path: Path) -> Optional[tuple[int, int]]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def status_path(path: Optional[str | Path] = None) -> Path:
    if path:
        return Path(path).expanduser()
    configured = os.environ.get("ABHIAI_ROUTE_SOURCES_STATUS")
    if configured:
        return Path(configured).expanduser()
    return runtime_root() / "route_sources" / "status.json"


def load_registry() -> dict[str, Any]:
    signature = file_signature(SOURCES_PATH)
    if signature is None:
        return json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    cached = _REGISTRY_CACHE.get(signature)
    if cached is not None:
        return cached
    payload = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    _REGISTRY_CACHE[signature] = payload
    return payload


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_fetch(url: str, method: str, timeout: float) -> tuple[int, dict[str, str]]:
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if method == "GET":
        headers["Range"] = "bytes=0-0"
    request = Request(url, method=method, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        if method == "GET":
            response.read(1)
        return int(response.status), dict(response.headers.items())


def check_source(
    source: dict[str, Any],
    timeout: float = 6.0,
    fetch: Optional[Any] = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": source.get("id"),
        "name": source.get("name"),
        "url": source.get("url"),
        "checkMode": source.get("check_mode", "none"),
        "checkedAt": _iso_now(),
        "checkedAtEpoch": time.time(),
        "state": "unknown",
        "httpStatus": None,
        "message": "No check was recorded.",
    }
    mode = source.get("check_mode", "http_head_get" if source.get("url") else "none")
    result["checkMode"] = mode
    url = source.get("url")
    if mode == "none" or not url:
        result["state"] = "not_checkable"
        result["message"] = "Estimate or offline source; no live check is applicable."
        return result
    if mode != "http_head_get":
        result["state"] = "unreachable"
        result["message"] = f"Unknown check mode: {mode}"
        return result

    fetcher = fetch or default_fetch
    try:
        status, _ = fetcher(url, "HEAD", timeout)
        if status in FALLBACK_GET_STATUSES:
            status, _ = fetcher(url, "GET", timeout)
    except HTTPError as exc:
        if exc.code in FALLBACK_GET_STATUSES:
            try:
                status, _ = fetcher(url, "GET", timeout)
            except HTTPError as fallback_error:
                result["httpStatus"] = fallback_error.code
                result["state"] = (
                    "blocked" if fallback_error.code in {401, 403} else "unreachable"
                )
                result["message"] = (
                    f"Source returned HTTP {exc.code} on HEAD and "
                    f"HTTP {fallback_error.code} on GET."
                )
                return result
            except Exception as fallback_exc:
                result["httpStatus"] = exc.code
                result["state"] = "unreachable"
                result["message"] = f"HEAD and GET checks failed: {type(fallback_exc).__name__}"
                return result
        else:
            result["httpStatus"] = exc.code
            result["state"] = "blocked" if exc.code in {401, 403} else "unreachable"
            result["message"] = f"Source returned HTTP {exc.code}."
            return result
    except Exception as exc:
        result["state"] = "unreachable"
        result["message"] = f"Source check failed: {type(exc).__name__}"
        return result

    result["httpStatus"] = status
    if 200 <= status < 400:
        result["state"] = "ok"
        result["message"] = "Source URL is reachable."
    elif status in {401, 403}:
        result["state"] = "blocked"
        result["message"] = f"Source URL is reachable but access is restricted (HTTP {status})."
    else:
        result["state"] = "unreachable"
        result["message"] = f"Source returned HTTP {status}."
    return result


class RouteSourceStatusStore:
    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = status_path(path)

    def load(self) -> dict[str, Any]:
        signature = file_signature(self.path)
        key = (str(self.path), signature)
        cached = _STATUS_CACHE.get(key)
        if cached is not None:
            return cached
        if signature is None:
            payload: dict[str, Any] = {}
        else:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                raw = None
            payload = raw if isinstance(raw, dict) else {}
        _STATUS_CACHE[key] = payload
        return payload

    def save(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return payload

    def summary(self) -> dict[str, Any]:
        return summarise_status(self.load())

    def results_by_name(self) -> dict[str, dict[str, Any]]:
        summary = self.summary()
        return {source["name"]: source for source in summary["sources"]}


def summarise_status(status: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    registry = load_registry()
    results = (status or {}).get("results", {})
    if not isinstance(results, dict):
        results = {}
    now = time.time()
    sources: list[dict[str, Any]] = []
    attention: list[str] = []
    unknown: list[str] = []

    for source in registry.get("sources", []):
        result = results.get(source.get("id"), {})
        if not isinstance(result, dict):
            result = {}
        state = result.get("state", "unknown")
        checked_epoch = result.get("checkedAtEpoch")
        check_age_days: Optional[float] = None
        if checked_epoch:
            check_age_days = round(max(0.0, now - float(checked_epoch)) / 86400.0, 1)
        freshness_days = source.get("freshness_days")
        message = result.get("message", "No check was recorded.")
        if state == "ok" and check_age_days is not None and freshness_days:
            if check_age_days > float(freshness_days):
                state = "stale"
                message = (
                    f"Last successful check is {check_age_days} days old "
                    f"(limit {freshness_days})."
                )
        if state in {"stale", "unreachable", "blocked"}:
            attention.append(source["id"])
        elif state == "unknown":
            unknown.append(source["id"])
        sources.append(
            {
                "id": source.get("id"),
                "name": source.get("name"),
                "kind": source.get("kind"),
                "license": source.get("license"),
                "redistributable": source.get("redistributable"),
                "url": source.get("url"),
                "checkMode": source.get("check_mode", "none"),
                "freshnessDays": freshness_days,
                "state": state,
                "checkedAt": result.get("checkedAt"),
                "checkAgeDays": check_age_days,
                "httpStatus": result.get("httpStatus"),
                "message": message,
            }
        )

    if attention:
        overall = "attention"
    elif unknown:
        overall = "unknown"
    else:
        overall = "fresh"
    return {
        "schemaVersion": 1,
        "overall": overall,
        "checkedAt": (status or {}).get("checkedAt"),
        "attention": attention,
        "unknown": unknown,
        "sources": sources,
        "note": (
            "Checks confirm URL reachability only. They do not confirm live schedules, "
            "fares, safety, or data accuracy."
        ),
    }


def refresh_source_checks(
    timeout: float = 6.0,
    fetch: Optional[Any] = None,
    path: Optional[str | Path] = None,
) -> dict[str, Any]:
    store = RouteSourceStatusStore(path)
    registry = load_registry()
    results = {
        source["id"]: check_source(source, timeout=timeout, fetch=fetch)
        for source in registry.get("sources", [])
    }
    payload = {
        "schema_version": 1,
        "checkedAt": _iso_now(),
        "checkedAtEpoch": time.time(),
        "results": results,
    }
    store.save(payload)
    return summarise_status(store.load())
