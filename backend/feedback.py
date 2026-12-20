from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional

from model.paths import runtime_root


class FeedbackStore:
    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = (
            Path(path).expanduser()
            if path
            else runtime_root() / "feedback" / "jokes.jsonl"
        )
        self._lock = threading.Lock()

    def log(
        self,
        *,
        message: str,
        joke: str,
        sentiment: str,
        session_id: Optional[str],
    ) -> None:
        if not joke.strip():
            return
        record = {
            "timestamp": time.time(),
            "sentiment": sentiment,
            "message": message[:500],
            "joke": joke[:1000],
            "session": (session_id or "")[:128],
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            return
