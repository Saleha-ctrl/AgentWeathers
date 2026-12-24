import json

import pandas as pd
import pytest

from src.agents.alerts import aqi_alerts, generate_alerts, weather_alerts
from src.aqi import pipeline as aqi_pipeline
from src.aqi.categories import aqi_category
from src.aqi.open_meteo_air_quality import parse_modeled_air_quality
from src.aqi.readiness import assess_readiness
from src.config import DEFAULT_ALERT_THRESHOLDS, load_alert_thresholds
from src.ingestion.validation import DataValidationError

NOW = pd.Timestamp("2026-12-13T14:20:00Z")


@pytest.mark.parametrize("v,cat", [(0, "Good"), (50, "Good"), (51, "Moderate"), (150, "Unhealthy for Sensitive Groups"),
                                    (151, "Unhealthy"), (250, "Very Unhealthy"), (301, "Hazardous"), (None, "Unknown"), ("x", "Unknown")])
def test_aqi_category(v, cat):
    assert aqi_category(v) == cat


def hourly_aqi(n, start="2026-01-01"):
    ts = pd.date_range(start, periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp": ts, "aqi": 100.0, "pm25": 40.0})


def test_48_observations_are_not_enough_for_supervised_training():
    r = assess_readiness(hourly_aqi(48))
    assert r["ready_for_supervised_training"] is False and r["observations"] == 48
    assert any("48 observations" in x for x in r["reasons_not_ready"])


def test_long_continuous_history_is_ready():
    assert assess_readiness(hourly_aqi(24 * 90))["ready_for_supervised_training"] is True


def test_sparse_long_history_is_not_ready():
    df = hourly_aqi(24 * 90).iloc[::6]
    r = assess_readiness(df)
    assert not r["ready_for_supervised_training"] and any("coverage" in x for x in r["reasons_not_ready"])


def test_empty_archive_readiness_does_not_crash():
    assert assess_readiness(pd.DataFrame(columns=["timestamp", "aqi", "pm25"]))["ready_for_supervised_training"] is False


def modeled_payload(n=48):
    t = pd.date_range("2026-12-13", periods=n, freq="h", tz="UTC")
    return {"hourly": {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t], "pm2_5": [50.0] * n, "us_aqi": [120] * n}}


def test_modeled_aqi_is_labelled_as_estimate():
    df = parse_modeled_air_quality(modeled_payload())
    assert (df.source == "modeled_estimate").all()


@pytest.mark.parametrize("bad", [None, {}, {"hourly": {"time": []}}, {"hourly": {"time": ["2026-12-13T00:00"], "pm2_5": [1]}}])
def test_modeled_aqi_bad_payload_rejected(bad):
    with pytest.raises(DataValidationError):
        parse_modeled_air_quality(bad)


def observed(minutes_old):
    ts = NOW - pd.Timedelta(minutes=minutes_old)
    return pd.DataFrame({"timestamp": [ts], "aqi": [240.0], "pm25": [150.0]})


def test_aqi_status_fresh_observation_and_modeled_estimate():
    s = aqi_pipeline.get_aqi_status(now=NOW, fetch_observed=lambda: observed(30), fetch_modeled=lambda: parse_modeled_air_quality(modeled_payload()))
    assert s["observed"]["fresh"] and s["observed"]["category"] == "Very Unhealthy"
    assert s["modeled_forecast"]["not_observed"] is True and s["modeled_forecast"]["label"] == "modeled_estimate"
    assert s["ml_forecast"]["available"] is False and "not trained" in s["ml_forecast"]["reason"]


def test_aqi_status_stale_observation_flagged():
    s = aqi_pipeline.get_aqi_status(now=NOW, fetch_observed=lambda: observed(60 * 10), fetch_modeled=lambda: parse_modeled_air_quality(modeled_payload()))
    assert s["observed"]["available"] and not s["observed"]["fresh"]


def test_aqi_status_with_all_sources_failing_does_not_raise(monkeypatch):
    monkeypatch.setattr(aqi_pipeline, "load_observed_aqi", lambda: pd.DataFrame(columns=["timestamp", "aqi", "pm25"]))
    def boom(): raise RuntimeError("down")
    s = aqi_pipeline.get_aqi_status(now=NOW, fetch_observed=boom, fetch_modeled=boom)
    assert s["observed"]["available"] is False and s["modeled_forecast"]["available"] is False


def rec(**kw):
    base = {"forecast_time": "2026-12-13T12:00:00+00:00", "temp": 25.0, "precipitation": 0.0, "rain_probability": 10.0,
            "humidity": 50.0, "uv_index": 2.0, "wind_speed": 8.0, "wind_direction": 90.0}
    return {**base, **kw}


def test_benign_weather_has_no_alerts():
    assert weather_alerts([rec()] * 24, "ml_model", DEFAULT_ALERT_THRESHOLDS) == []


def test_each_weather_alert_type_fires():
    th = DEFAULT_ALERT_THRESHOLDS
    kinds = lambda **kw: {a["type"] for a in weather_alerts([rec(**kw)], "x", th)}  # noqa: E731
    assert "heat" in kinds(temp=41) and "extreme_heat" in kinds(temp=46) and "cold" in kinds(temp=1)
    assert "rain_probability" in kinds(rain_probability=80) and "heavy_rain" in kinds(precipitation=9)
    assert "wind" in kinds(wind_speed=45) and "strong_wind" in kinds(wind_speed=70) and "uv" in kinds(uv_index=9)


def test_heavy_rain_triggers_on_24h_total():
    assert any(a["type"] == "heavy_rain" for a in weather_alerts([rec(precipitation=1.2)] * 24, "x", DEFAULT_ALERT_THRESHOLDS))


def test_thresholds_are_configurable():
    fc = {"ml": [rec(temp=30.0)], "valid": {"ml": True}}
    assert generate_alerts(fc, None, {"aqi_unhealthy": 999}) and not [a for a in generate_alerts(fc, {"observed": {"available": True, "value": 10, "fresh": True}}) if a["type"] == "heat"]
    assert any(a["type"] == "heat" for a in generate_alerts(fc, None, {"heat_warning_c": 25.0}))


def test_threshold_file_overrides(tmp_path, monkeypatch):
    (tmp_path / "alert_thresholds.json").write_text(json.dumps({"wind_warning_kmh": 10.0}))
    monkeypatch.setattr("src.config.CONFIG_DIR", tmp_path)
    assert load_alert_thresholds()["wind_warning_kmh"] == 10.0


def test_aqi_alert_levels_and_stale_handling():
    th = DEFAULT_ALERT_THRESHOLDS
    mk = lambda v, fresh=True: {"observed": {"available": True, "value": v, "fresh": fresh, "age_hours": 9, "timestamp": "t"}}  # noqa: E731
    assert aqi_alerts(mk(80), th) == []
    assert aqi_alerts(mk(160), th)[0]["level"] == "warning"
    assert aqi_alerts(mk(240), th)[0]["level"] == "severe"
    assert aqi_alerts(mk(320), th)[0]["level"] == "severe"
    assert aqi_alerts(mk(240, fresh=False), th)[0]["type"] == "aqi_stale"
    assert aqi_alerts({"observed": {"available": False}}, th)[0]["type"] == "aqi_unavailable"


def test_modeled_aqi_alert_is_labelled_as_estimate():
    aq = {"observed": {"available": False}, "modeled_forecast": {"available": True, "values": [{"aqi": 220.0, "forecast_time": "t"}]}}
    a = [x for x in aqi_alerts(aq, DEFAULT_ALERT_THRESHOLDS) if x["type"] == "aqi_modeled"][0]
    assert "estimate" in a["message"] and a["source"] == "cams_modeled_estimate"


def test_invalid_source_does_not_generate_alerts():
    fc = {"ml": [rec(temp=50)], "valid": {"ml": False}}
    assert not [a for a in generate_alerts(fc, None) if a["type"] == "extreme_heat"]
