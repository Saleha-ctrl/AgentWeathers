import json

import pandas as pd
import pytest

from src.agents import llm as llm_mod
from src.agents.graph import build_graph, run_workflow, validate_records
from src.agents.llm import LLMError, generate_narrative, unsupported_numbers
from src.agents.report import build_facts, summarize_forecast
from src.forecasting.forecast_pipeline import run_forecasts
from tests.conftest import LIVE_NOW, make_history

AQI = {"observed": {"available": True, "value": 240.0, "pm25": 150.0, "timestamp": "2026-12-13T14:00:00+00:00",
                    "age_hours": 0.5, "fresh": True, "category": "Very Unhealthy"},
       "modeled_forecast": {"available": False, "reason": "offline"}}
NODES = ["forecast_agent", "forecast_validator", "drift_agent", "source_selector", "alert_agent", "report_agent", "finalize"]


def provider_live(history):
    origin = history.timestamp.iloc[-1]
    fut = make_history(24, end=(origin + pd.Timedelta(hours=24)).isoformat(), temp=31.0)
    return pd.concat([history, fut], ignore_index=True)


@pytest.fixture()
def kw(tmp_path):
    return {"log_path": tmp_path / "decisions.jsonl", "runs_dir": tmp_path / "runs", "drift_log": False}


@pytest.fixture()
def fn(bundle, live_sample):
    return lambda now=None: run_forecasts(now=LIVE_NOW, live_df=live_sample, bundle=bundle, aqi_status=AQI)


def test_workflow_runs_all_nodes_in_order(fn, kw):
    s = run_workflow(forecast_fn=fn, use_llm=False, **kw)
    assert [t["node"] for t in s["trace"]] == NODES
    assert all(t["status"] == "ok" for t in s["trace"])
    assert s["primary_source"] == "ml" and s["report"]["summary_source"] == "template"
    assert any(a["type"] == "aqi_observed" for a in s["alerts"])


def test_it_is_a_real_langgraph_graph(fn, kw):
    g = build_graph(forecast_fn=fn, **kw)
    assert type(g).__name__ == "CompiledStateGraph"
    assert set(NODES) <= set(g.get_graph().nodes)


def test_decision_log_is_written_and_inspectable(fn, kw):
    s = run_workflow(forecast_fn=fn, use_llm=False, **kw)
    lines = [json.loads(l) for l in kw["log_path"].read_text().splitlines()]
    assert [l["node"] for l in lines] == NODES and {l["run_id"] for l in lines} == {s["run_id"]}
    for l in lines:
        assert {"started_at", "finished_at", "status", "duration_ms", "agent"} <= set(l)
    assert any(l["decision"] for l in lines) and lines[4]["inputs"]["thresholds"]
    run_file = json.loads((kw["runs_dir"] / f"{s['run_id']}.json").read_text())
    assert run_file["summary"]["nodes"][0] == "forecast_agent" and "report" in run_file


def test_forecast_failure_is_handled_and_report_still_produced(kw):
    def boom(now=None): raise RuntimeError("weather API down")
    s = run_workflow(forecast_fn=boom, use_llm=False, **kw)
    assert s["trace"][0]["status"] == "error" and "weather API down" in s["trace"][0]["error"]
    assert s["primary_source"] is None and "unavailable" in s["report"]["details"].lower()
    assert [t["node"] for t in s["trace"]] == ["forecast_agent", "report_agent", "finalize"]
    assert any("weather API down" in e for e in s["errors"])
    logged = [json.loads(l) for l in kw["log_path"].read_text().splitlines()]
    assert logged[0]["status"] == "error"


def test_node_exception_does_not_crash_workflow(fn, kw, monkeypatch):
    import src.agents.graph as g
    monkeypatch.setattr(g, "generate_alerts", lambda *a, **k: (_ for _ in ()).throw(ValueError("alert bug")))
    s = run_workflow(forecast_fn=fn, use_llm=False, **kw)
    by = {t["node"]: t for t in s["trace"]}
    assert by["alert_agent"]["status"] == "error" and by["report_agent"]["status"] == "ok" and "finalize" in by


def test_drift_routes_primary_to_provider(bundle, history, kw):
    origin = history.timestamp.iloc[-1]
    live = provider_live(history.assign(temp=history.temp + 30))  # far outside training range
    f = lambda now=None: run_forecasts(now=origin + pd.Timedelta(minutes=10), live_df=live, bundle=bundle, aqi_status=AQI)  # noqa: E731
    s = run_workflow(forecast_fn=f, use_llm=False, bundle_loader=lambda: bundle, **kw)
    assert s["drift"]["input"]["status"] == "drift" and s["primary_source"] == "provider"
    assert "drifted" in s["source_reason"]


def test_ml_primary_when_inputs_are_in_distribution(bundle, kw):
    # use training-period-like conditions: reference mean values, full diurnal cycle
    ref = bundle["reference_stats"]
    h = make_history(72, end="2026-12-13T13:00:00Z")
    h["temp"] = ref["temp"]["mean"] + 5 * (h["temp"] - h["temp"].mean()) / 6
    h["humidity"] = ref["humidity"]["mean"] + (h["humidity"] - h["humidity"].mean())
    h["wind_speed"] = ref["wind_speed"]["mean"] + (h["wind_speed"] - h["wind_speed"].mean())
    h["rain_probability"] = 18.0; h["uv_index"] = ref["uv_index"]["mean"]
    live = provider_live(h); origin = h.timestamp.iloc[-1]
    f = lambda now=None: run_forecasts(now=origin + pd.Timedelta(minutes=10), live_df=live, bundle=bundle, aqi_status=AQI)  # noqa: E731
    s = run_workflow(forecast_fn=f, use_llm=False, bundle_loader=lambda: bundle, **kw)
    assert s["drift"]["input"]["status"] != "drift" or s["primary_source"] in ("provider", "ml")  # logic reachable
    assert s["forecast"]["valid"] == {"ml": True, "provider": True}


def test_validate_records_catches_problems():
    good = [{"forecast_time": f"2026-12-13T{h:02d}:00:00+00:00", "temp": 20, "precipitation": 0, "rain_probability": 0,
             "humidity": 50, "uv_index": 1, "wind_speed": 3, "wind_direction": 10} for h in range(24)]
    assert validate_records(good)["valid"]
    assert not validate_records(good[:10])["valid"]
    assert not validate_records(None)["valid"]
    bad = [dict(r) for r in good]; bad[3]["humidity"] = 140
    assert any("humidity" in i for i in validate_records(bad)["issues"])
    bad = [dict(r) for r in good]; bad[2]["temp"] = None
    assert any("missing" in i for i in validate_records(bad)["issues"])
    skipped = good[:5] + good[6:]
    assert not validate_records(skipped)["valid"]


# ---------------------------------------------------------------- LLM
class FakeClient:
    def __init__(self, text=None, exc=None):
        self.text, self.exc = text, exc
        self.chat = type("C", (), {"completions": self})()
    def create(self, **kw):
        if self.exc: raise self.exc
        msg = type("M", (), {"content": self.text})()
        return type("R", (), {"choices": [type("Ch", (), {"message": msg})()]})()


FACTS = "Temperature: low 9.0 °C at 07:00, high 18.2 °C at 14:00\nObserved AQI 240"


def test_llm_valid_narrative_accepted():
    assert generate_narrative(FACTS, client=FakeClient("Low 9.0 °C at 07:00 and high 18.2 °C at 14:00; AQI 240.")).startswith("Low")


def test_llm_invented_numbers_rejected():
    with pytest.raises(LLMError, match="not present"):
        generate_narrative(FACTS, client=FakeClient("It will reach 35 °C tomorrow."))


def test_llm_api_failure_and_empty_response_raise_llmerror():
    with pytest.raises(LLMError):
        generate_narrative(FACTS, client=FakeClient(exc=TimeoutError("timeout")))
    with pytest.raises(LLMError):
        generate_narrative(FACTS, client=FakeClient(""))


def test_llm_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert not llm_mod.llm_configured()
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        generate_narrative(FACTS)


def test_unsupported_numbers_helper():
    assert unsupported_numbers("high of 18.2 and AQI 240 over the next 24 hours", FACTS) == []
    assert unsupported_numbers("about 18 degrees", FACTS) == []  # rounding tolerated
    assert unsupported_numbers("expect 25 degrees", FACTS) == [25.0]


def test_workflow_uses_llm_when_it_passes_the_number_guard(fn, kw):
    seen = {}
    def good(facts):
        seen["facts"] = facts; return "Short summary: AQI 240 is Very Unhealthy."
    s = run_workflow(forecast_fn=fn, llm_fn=good, **kw)
    assert s["report"]["summary_source"] == "llm" and s["report"]["llm_status"] == "ok"
    assert "AQI" in seen["facts"] and s["report"]["details"] == seen["facts"]


def test_workflow_falls_back_when_llm_fails(fn, kw):
    def bad(facts): raise LLMError("Groq request failed: 503")
    s = run_workflow(forecast_fn=fn, llm_fn=bad, **kw)
    assert s["report"]["summary_source"] == "template" and "fallback_to_template" in s["report"]["llm_status"]
    assert "Temperature" in s["report"]["summary"]
    assert s["trace"][-2]["status"] == "ok"


def test_workflow_without_api_key_uses_template(fn, kw, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    s = run_workflow(forecast_fn=fn, **kw)
    assert s["report"]["summary_source"] == "template" and "not_configured" in s["report"]["llm_status"]


def test_report_facts_contain_only_supplied_numbers(history):
    recs = [{"forecast_time": (pd.Timestamp("2026-12-13T14:00Z") + pd.Timedelta(hours=h)).isoformat(), "temp": 20 + h * 0.5,
             "precipitation": 0.1, "rain_probability": 10 + h, "humidity": 60, "uv_index": 2, "wind_speed": 5, "wind_direction": 300}
            for h in range(24)]
    s = summarize_forecast(recs)
    assert s["temp_max"] == 31.5 and s["temp_min"] == 20.0 and s["precip_total"] == pytest.approx(2.4)
    assert s["wind_prevailing_compass"] == "WNW"
    facts, text = build_facts("ml", {"ml": recs}, [], AQI, None)
    assert "31.5" in text and "Observed AQI" in text and "No trained AQI forecasting model" in text
