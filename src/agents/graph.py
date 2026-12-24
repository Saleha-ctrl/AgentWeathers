"""LangGraph workflow: Forecast -> Validate -> Drift -> Source selection -> Alerts -> Report -> Log.

Edges
-----
START -> forecast_agent
forecast_agent --(result present)--> forecast_validator ; --(failed)--> report_agent
forecast_validator -> drift_agent -> source_selector
source_selector --(usable forecast)--> alert_agent -> report_agent ; --(none)--> report_agent
report_agent -> finalize -> END
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents import llm as llm_mod
from src.agents.alerts import generate_alerts
from src.agents.report import SOURCE_LABELS, build_facts
from src.agents.state import AgentState
from src.agents.tracing import traced, write_event
from src.config import DECISION_LOG_PATH, LOGS_DIR, VALID_RANGES, load_alert_thresholds
from src.monitoring.drift import check_input_drift, log_drift_event
from src.monitoring.performance import evaluate_matured_forecasts

logger = logging.getLogger(__name__)
FORECAST_VARS = ["temp", "precipitation", "rain_probability", "humidity", "uv_index", "wind_speed", "wind_direction"]


def frame_to_records(df: pd.DataFrame) -> list[dict]:
    out = df.copy()
    out["forecast_time"] = pd.to_datetime(out["forecast_time"], utc=True).map(lambda t: t.isoformat())
    return [{k: (round(float(v), 3) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v else v)
             for k, v in r.items()} for r in out.to_dict("records")]


def validate_records(records: list[dict] | None) -> dict:
    """Check schema, 24 consecutive hourly steps, NaNs and physical ranges."""
    issues: list[str] = []
    if not records:
        return {"valid": False, "issues": ["no forecast records"]}
    if len(records) != 24:
        issues.append(f"expected 24 hourly steps, got {len(records)}")
    df = pd.DataFrame(records)
    missing = [v for v in FORECAST_VARS + ["forecast_time"] if v not in df]
    if missing:
        return {"valid": False, "issues": issues + [f"missing columns: {missing}"]}
    times = pd.to_datetime(df["forecast_time"], utc=True)
    if not (times.diff().dropna() == pd.Timedelta(hours=1)).all():
        issues.append("timestamps are not consecutive hourly steps")
    for v in FORECAST_VARS:
        n_nan = int(df[v].isna().sum())
        if n_nan:
            issues.append(f"{v}: {n_nan} missing values")
        lo, hi = VALID_RANGES[v]
        bad = int(((df[v] < lo) | (df[v] > hi)).sum())
        if bad:
            issues.append(f"{v}: {bad} values outside [{lo}, {hi}]")
    return {"valid": not issues, "issues": issues}


def build_graph(forecast_fn: Callable | None = None, bundle_loader: Callable | None = None,
                llm_fn: Callable | None = None, log_path: Path | None = DECISION_LOG_PATH,
                runs_dir: Path | None = LOGS_DIR / "agent_runs", drift_log: bool = True,
                thresholds: dict | None = None, prefer: str = "ml"):
    """Compile the workflow. All external effects are injectable for testing."""
    if forecast_fn is None:
        from src.forecasting.forecast_pipeline import run_forecasts as forecast_fn
    if bundle_loader is None:
        from src.forecasting.ml_forecast import load_bundle as bundle_loader
    llm_fn = llm_fn or llm_mod.generate_narrative

    # ---------------------------------------------------------- Forecast Agent
    @traced("forecast_agent", "Forecast Agent", log_path)
    def forecast_agent(state: AgentState):
        now = state.get("config", {}).get("now")
        result = forecast_fn(now=now) if now else forecast_fn()
        forecast = {"origin": result.get("origin"), "current": result.get("current"),
                    "ml": frame_to_records(result["ml"]["frame"]) if result.get("ml") else None,
                    "ml_meta": result["ml"]["meta"] if result.get("ml") else None,
                    "provider": frame_to_records(result["provider"]) if result.get("provider") is not None else None,
                    "aqi": result.get("aqi")}
        return {"result": result, "forecast": forecast,
                "errors": [f"forecast_agent: {e}" for e in result.get("errors", [])],
                "_decision": f"ml={'yes' if forecast['ml'] else 'no'}, provider={'yes' if forecast['provider'] else 'no'}",
                "_outputs": {"origin": forecast["origin"], "ml_rows": len(forecast["ml"] or []),
                             "provider_rows": len(forecast["provider"] or [])}}

    @traced("forecast_validator", "Forecast Agent", log_path)
    def forecast_validator(state: AgentState):
        fc = dict(state["forecast"])
        validation = {s: validate_records(fc.get(s)) for s in ("ml", "provider")}
        fc["valid"] = {s: v["valid"] for s, v in validation.items()}
        return {"validation": validation, "forecast": fc,
                "_decision": "; ".join(f"{s}: {'valid' if v['valid'] else 'INVALID ' + str(v['issues'])}"
                                       for s, v in validation.items()),
                "_inputs": {"ml_rows": len(fc.get("ml") or []), "provider_rows": len(fc.get("provider") or [])}}

    # ------------------------------------------------------ Drift Monitoring Agent
    @traced("drift_agent", "Drift Monitoring Agent", log_path)
    def drift_agent(state: AgentState):
        history = state["result"].get("history")
        drift: dict = {}
        if history is None:
            drift["input"] = {"status": "insufficient_data", "message": "No usable weather history for drift checks."}
        else:
            try:
                drift["input"] = check_input_drift(history, bundle_loader())
            except (FileNotFoundError, ValueError) as exc:
                drift["input"] = {"status": "no_reference", "message": f"Model bundle unavailable: {exc}"}
            try:
                drift["performance"] = evaluate_matured_forecasts(history)
            except Exception as exc:  # noqa: BLE001
                drift["performance"] = {"status": "error", "message": str(exc)}
        if drift_log and drift["input"].get("status") in ("drift", "moderate"):
            log_drift_event(drift["input"])
        return {"drift": drift, "_decision": f"input drift status = {drift['input'].get('status')}; "
                f"performance status = {drift.get('performance', {}).get('status', 'n/a')}",
                "_outputs": {"flagged": drift["input"].get("flagged", [])}}

    # --------------------------------------------------------- Source selection
    @traced("source_selector", "Forecast Agent", log_path)
    def source_selector(state: AgentState):
        valid = state["forecast"].get("valid", {})
        drift_status = state.get("drift", {}).get("input", {}).get("status")
        ml_ok, prov_ok = valid.get("ml", False), valid.get("provider", False)
        if prefer == "ml" and ml_ok and drift_status != "drift":
            primary, reason = "ml", "ML forecast valid and inputs resemble the training distribution"
        elif prov_ok:
            primary = "provider"
            reason = ("ML forecast unavailable/invalid" if not ml_ok else
                      "inputs drifted from the training distribution, so the provider forecast is shown as primary"
                      if drift_status == "drift" else "provider preferred by configuration")
        elif ml_ok:
            primary, reason = "ml", "only the ML forecast is available" + (
                " (inputs have drifted from the training distribution; treat with caution)" if drift_status == "drift" else "")
        else:
            primary, reason = None, "no valid forecast source"
        return {"primary_source": primary, "source_reason": reason,
                "_decision": f"primary={primary}: {reason}"}

    # --------------------------------------------------------------- Alert Agent
    @traced("alert_agent", "Alert Agent", log_path)
    def alert_agent(state: AgentState):
        alerts = generate_alerts(state["forecast"], state["forecast"].get("aqi"), thresholds)
        return {"alerts": alerts, "_decision": f"{len(alerts)} alert(s)",
                "_inputs": {"thresholds": {**load_alert_thresholds(), **(thresholds or {})}},
                "_outputs": [f"{a['level']}:{a['type']}" for a in alerts]}

    # -------------------------------------------------------------- Report Agent
    @traced("report_agent", "Report Agent", log_path)
    def report_agent(state: AgentState):
        primary = state.get("primary_source")
        fc = state.get("forecast") or {}
        alerts = state.get("alerts", [])
        facts, facts_text = build_facts(primary, fc, alerts, fc.get("aqi"), state.get("drift"),
                                        state.get("source_reason", ""))
        report = {"details": facts_text, "summary": facts_text, "summary_source": "template",
                  "llm_status": "disabled", "primary_source": primary,
                  "source_label": SOURCE_LABELS.get(primary, "none")}
        if state.get("errors"):
            report["errors"] = list(state["errors"])
        use_llm = state.get("config", {}).get("use_llm", True)
        if primary and use_llm:
            if llm_fn is llm_mod.generate_narrative and not llm_mod.llm_configured():
                report["llm_status"] = "not_configured (set GROQ_API_KEY)"
            else:
                try:
                    report["summary"] = llm_fn(facts_text)
                    report["summary_source"], report["llm_status"] = "llm", "ok"
                except llm_mod.LLMError as exc:
                    report["llm_status"] = f"fallback_to_template: {exc}"
                    logger.warning("LLM report fallback: %s", exc)
        return {"report": report, "_decision": f"summary from {report['summary_source']} (llm: {report['llm_status'][:80]})",
                "_inputs": {"facts": facts_text}}

    # ------------------------------------------------------------------ Finalize
    @traced("finalize", "Decision Logging", log_path)
    def finalize(state: AgentState):
        summary = {"run_id": state["run_id"], "started_at": state["started_at"],
                   "finished_at": datetime.now(timezone.utc).isoformat(), "primary_source": state.get("primary_source"),
                   "n_alerts": len(state.get("alerts", [])), "errors": state.get("errors", []),
                   "nodes": [t["node"] for t in state.get("trace", [])]}
        if runs_dir is not None:
            try:
                runs_dir.mkdir(parents=True, exist_ok=True)
                (runs_dir / f"{state['run_id']}.json").write_text(json.dumps(
                    {"summary": summary, "trace": state.get("trace", []), "alerts": state.get("alerts", []),
                     "report": state.get("report")}, indent=2, default=str))
            except OSError as exc:
                logger.warning("Could not write run file: %s", exc)
        return {"summary": summary, "_decision": "run summary written", "_outputs": summary}

    def after_forecast(state: AgentState):
        return "forecast_validator" if state.get("forecast") else "report_agent"

    def after_selection(state: AgentState):
        return "alert_agent" if state.get("primary_source") else "report_agent"

    g = StateGraph(AgentState)
    for name, fn in [("forecast_agent", forecast_agent), ("forecast_validator", forecast_validator),
                     ("drift_agent", drift_agent), ("source_selector", source_selector),
                     ("alert_agent", alert_agent), ("report_agent", report_agent), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "forecast_agent")
    g.add_conditional_edges("forecast_agent", after_forecast, ["forecast_validator", "report_agent"])
    g.add_edge("forecast_validator", "drift_agent")
    g.add_edge("drift_agent", "source_selector")
    g.add_conditional_edges("source_selector", after_selection, ["alert_agent", "report_agent"])
    g.add_edge("alert_agent", "report_agent")
    g.add_edge("report_agent", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


def run_workflow(now: str | None = None, use_llm: bool = True, **graph_kwargs) -> AgentState:
    """Run one full workflow execution and return the final state."""
    graph = build_graph(**graph_kwargs)
    init: AgentState = {"run_id": uuid.uuid4().hex[:12], "started_at": datetime.now(timezone.utc).isoformat(),
                        "config": {"now": now, "use_llm": use_llm}, "trace": [], "errors": [],
                        "forecast": None, "validation": {}, "drift": {}, "primary_source": None,
                        "source_reason": "", "alerts": []}
    return graph.invoke(init)


if __name__ == "__main__":
    from src.config import setup_logging
    setup_logging()
    final = run_workflow()
    print(final["report"]["summary"], "\n\n", final["report"]["details"])
    print("\nTrace:", [(t["node"], t["status"]) for t in final["trace"]])
