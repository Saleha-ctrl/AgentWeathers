"""Shared LangGraph state for the AgentWeathers workflow."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    run_id: str
    started_at: str
    config: dict[str, Any]          # {"now": iso|None, "use_llm": bool}
    result: dict[str, Any]          # raw pipeline output (frames) - not logged
    forecast: dict[str, Any]        # JSON-safe records: ml / provider / current / aqi / valid
    validation: dict[str, Any]
    drift: dict[str, Any]
    primary_source: str | None      # "ml" | "provider" | None
    source_reason: str
    alerts: list[dict[str, Any]]
    report: dict[str, Any]
    summary: dict[str, Any]
    # reducers: every node appends, nothing overwrites
    trace: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]
