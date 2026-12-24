import numpy as np
import pandas as pd
import pytest

from src.monitoring import drift, performance
from tests.conftest import make_history


def test_psi_identical_vs_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    assert drift.population_stability_index(a, rng.normal(0, 1, 2000)) < 0.1
    assert drift.population_stability_index(a, rng.normal(3, 1, 2000)) > 0.25


def test_psi_requires_enough_samples():
    with pytest.raises(ValueError):
        drift.population_stability_index([1, 2, 3], [1, 2, 3])


def test_input_drift_flags_shifted_temperature(bundle):
    h = make_history(48)
    shifted = h.assign(temp=h.temp + 25)
    d = drift.check_input_drift(shifted, bundle)
    assert d["status"] == "drift" and "temp" in d["flagged"]
    row = [f for f in d["features"] if f["feature"] == "temp"][0]
    assert row["outside_training_range_frac"] > 0.5


def test_input_drift_on_reference_like_data_is_not_flagged_for_distribution_it_matches(bundle):
    raw = pd.read_csv("data/raw/historical_weather.csv")
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    raw = raw.merge(pd.read_csv("data/raw/historical_forecast_features.csv").assign(timestamp=lambda d: pd.to_datetime(d.timestamp, utc=True))[["timestamp", "rain_probability", "uv_index"]],
                    on="timestamp", suffixes=("_x", ""))
    # 2 full days from the middle of the training window -> temperature should be in range
    d = drift.check_input_drift(raw.iloc[2000:2048], bundle)
    temp = [f for f in d["features"] if f["feature"] == "temp"][0]
    assert temp["outside_training_range_frac"] == 0


def test_drift_needs_enough_recent_data(bundle):
    assert drift.check_input_drift(make_history(10), bundle)["status"] == "insufficient_data"
    assert drift.check_input_drift(make_history(48), {})["status"] == "no_reference"


def test_drift_event_logging(tmp_path):
    p = tmp_path / "drift.jsonl"
    drift.log_drift_event({"status": "drift", "flagged": ["temp"], "message": "m"}, p)
    assert '"flagged": ["temp"]' in p.read_text()


def log_rows(n_hours, err=2.0, origin="2026-12-10T00:00:00Z"):
    ft = pd.date_range("2026-12-10T01:00Z", periods=n_hours, freq="h")
    frame = pd.DataFrame({"forecast_time": ft, "horizon_hours": range(1, n_hours + 1), "temp": 20.0 + err})
    return performance.forecast_run_to_rows(frame, "2026-12-10T00:05:00Z", origin, "ml_model")


def test_performance_claims_nothing_without_enough_matured_data(tmp_path):
    p = tmp_path / "log.csv"
    assert performance.evaluate_matured_forecasts(make_history(72), p)["status"] == "insufficient_reference_data"
    performance.append_forecast_log(log_rows(24), p)
    obs = make_history(24 * 6, end="2026-12-13T00:00:00Z", temp=20.0)
    r = performance.evaluate_matured_forecasts(obs, p)
    assert r["status"] == "insufficient_reference_data" and r["matured_pairs"] == 24


def test_performance_computes_realised_error_when_enough_pairs(tmp_path):
    p = tmp_path / "log.csv"
    performance.append_forecast_log(log_rows(72, err=2.0), p)
    obs = make_history(24 * 6, end="2026-12-13T00:00:00Z", temp=20.0)
    r = performance.evaluate_matured_forecasts(obs, p, min_pairs=48)
    assert r["status"] == "evaluated"
    assert [x for x in r["results"] if x["metric"] == "temp"][0]["mae"] == pytest.approx(2.0)


def test_forecast_log_deduplicates(tmp_path):
    p = tmp_path / "log.csv"
    performance.append_forecast_log(log_rows(24), p)
    out = performance.append_forecast_log(log_rows(24), p)
    assert len(out) == 24  # 24 hours x 1 metric present; second append adds nothing
