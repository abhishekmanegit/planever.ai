from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Iterator, Optional

try:
    import fcntl
except ImportError:
    fcntl = None

from model.paths import runtime_root

_FILE_LOCK = threading.Lock()


class RouteFeedbackStore:
    def __init__(self, path: Optional[str | Path] = None) -> None:
        configured = os.environ.get("ABHIAI_ROUTE_FEEDBACK")
        if path:
            self.path = Path(path).expanduser()
        elif configured:
            self.path = Path(configured).expanduser()
        else:
            self.path = runtime_root() / "feedback" / "routes.jsonl"

    def log(self, record: dict) -> dict:
        stored = dict(record)
        stored.setdefault("id", f"fb-{uuid.uuid4().hex[:12]}")
        stored.setdefault("timestamp", time.time())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _FILE_LOCK:
            with self.path.open("a", encoding="utf-8") as handle:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    handle.write(json.dumps(stored, ensure_ascii=False) + "\n")
                    handle.flush()
                finally:
                    if fcntl is not None:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return stored

    def iter_records(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with _FILE_LOCK:
            with self.path.open("r", encoding="utf-8") as handle:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
                try:
                    records = []
                    for line in handle:
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(record, dict):
                            records.append(record)
                finally:
                    if fcntl is not None:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        yield from records

    def stats(self) -> dict:
        records = list(self.iter_records())
        by_outcome: dict[str, int] = {}
        by_rating: dict[str, int] = {}
        for record in records:
            outcome = str(record.get("outcome", "unknown"))
            rating = str(record.get("rating", 0))
            by_outcome[outcome] = by_outcome.get(outcome, 0) + 1
            by_rating[rating] = by_rating.get(rating, 0) + 1
        return {
            "total": len(records),
            "byOutcome": by_outcome,
            "byRating": by_rating,
            "lastTimestamp": max(
                (float(record.get("timestamp", 0)) for record in records), default=None
            ),
        }
