"""Append-only JSONL audit log.

Every call records: time, team, tool, query and outcome. It never records raw API keys
(only a non-secret key label) and never records document content or document ids from
the results, so restricted material cannot leak through the log.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .auth import KEY_PATTERN

MAX_LOGGED_QUERY_CHARS = 500
OUTCOMES = {"ok", "no_results", "answered", "refused", "not_found", "unauthorized", "invalid", "error"}

logger = logging.getLogger("ska.audit")


def redact(text: str) -> str:
    """Scrub anything that looks like an API key from a user-supplied string."""
    text = KEY_PATTERN.sub("[REDACTED_KEY]", text)
    return text[:MAX_LOGGED_QUERY_CHARS]


class AuditLog:
    def __init__(self, path: Path | None):
        self._path = path
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        team: str,
        tool: str,
        query: str,
        outcome: str,
        key_id: str = "-",
        latency_ms: float | None = None,
        request_id: str | None = None,
    ) -> None:
        assert outcome in OUTCOMES, outcome
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request_id or uuid.uuid4().hex[:12],
            "team": team,
            "key_id": key_id,
            "tool": tool,
            "query": redact(query),
            "outcome": outcome,
        }
        if latency_ms is not None:
            entry["latency_ms"] = round(latency_ms, 1)
        line = json.dumps(entry, ensure_ascii=False)
        logger.info(line)
        if self._path is not None:
            with self._lock, self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class Timer:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000
