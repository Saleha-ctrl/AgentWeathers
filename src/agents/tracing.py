"""Decision logging: every node execution is recorded in state and a JSONL file."""
from __future__ import annotations

import functools
import json
import logging
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from src.config import DECISION_LOG_PATH

logger = logging.getLogger(__name__)


def _safe(obj, depth: int = 0):
    """Make ``obj`` JSON-serialisable and bounded in size for the log."""
    if depth > 4:
        return "..."
    if isinstance(obj, dict):
        return {str(k): _safe(v, depth + 1) for k, v in list(obj.items())[:40]}
    if isinstance(obj, (list, tuple)):
        return [_safe(v, depth + 1) for v in obj[:12]] + (["..."] if len(obj) > 12 else [])
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)[:200]


def write_event(event: dict, log_path: Path | None) -> None:
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_safe(event), default=str) + "\n")
    except OSError as exc:  # logging must never break the workflow
        logger.warning("Could not write decision log: %s", exc)


def traced(name: str, agent: str, log_path: Path | None = DECISION_LOG_PATH):
    """Wrap a node ``fn(state) -> update`` with timing, error capture and logging.

    A node may include ``_decision``, ``_inputs`` and ``_outputs`` keys in its
    update; they go to the trace and are removed from the state update.
    Exceptions are caught: the error is recorded and the graph continues.
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(state):
            started = datetime.now(timezone.utc)
            t0 = time.perf_counter()
            entry = {"run_id": state.get("run_id"), "node": name, "agent": agent,
                     "started_at": started.isoformat(), "status": "ok", "error": None}
            try:
                update = dict(fn(state) or {})
                entry["decision"] = update.pop("_decision", None)
                entry["inputs"] = update.pop("_inputs", None)
                entry["outputs"] = update.pop("_outputs", None)
            except Exception as exc:  # noqa: BLE001 - recorded, workflow degrades gracefully
                logger.exception("Node %s failed", name)
                update = {"errors": [f"{name}: {type(exc).__name__}: {exc}"]}
                entry.update(status="error", error=f"{type(exc).__name__}: {exc}",
                             traceback=traceback.format_exc(limit=3))
            entry["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            entry["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_event(entry, log_path)
            update["trace"] = [_safe(entry)]
            return update
        return wrapper
    return deco
