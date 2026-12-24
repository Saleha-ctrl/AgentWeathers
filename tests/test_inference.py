import numpy as np
import pandas as pd
import pytest

from src.forecasting import ml_forecast as mlf
from src.forecasting.forecast_pipeline import run_forecasts
from src.forecasting.provider_forecast import extract_provider_forecast
from src.forecasting.save_forecasts import result_to_rows
from tests.conftest import LIVE_NOW, make_history

VARS = ["temp", "precipitation", "rain_probability", "humidity", "uv_index", "wind_speed", "wind_direction"]


def test_forecast_has_24_hourly_rows_and_correct_schema(bundle, live_sample):
    res = mlf.predict_24h(live_sample, bundle, now=LIVE_NOW)
    f, meta = res["frame"], res["meta"]
    assert len(f) == 24 and list(f.horizon_hours) == list(range(1, 25))
    assert set(VARS) <= set(f.columns) and (f.source == "ml_model").all()
    assert (f.forecast_time.diff().dropna() == pd.Timedelta(hours=1)).all()
    assert f.forecast_time.iloc[0] == pd.Timestamp(meta["origin"]) + pd.Timedelta(hours=1)
    assert not f[VARS].isna().any().any()


def test_forecast_values_respect_physical_limits(bundle, live_sample):
    f = mlf.predict_24h(live_sample, bundle, now=LIVE_NOW)["frame"]
    assert f.precipitation.ge(0).all() and f.rain_probability.between(0, 100).all() and f.humidity.between(0, 100).all()
    assert f.uv_index.ge(0).all() and f.wind_speed.ge(0).all() and f.wind_direction.between(0, 360, inclusive="left").all()


def test_inference_uses_exactly_the_training_feature_columns(bundle, live_sample):
    hist, origin = mlf.prepare_history(live_sample, now=LIVE_NOW)
    X = mlf.build_inference_features(hist, bundle["feature_columns"], origin)
    assert list(X.columns) == bundle["feature_columns"] and X.shape == (1, 56) and not X.isna().any().any()


def test_forecast_ignores_data_after_the_origin(bundle, live_sample):
    ts = pd.to_datetime(live_sample.timestamp, utc=True)
    origin = pd.Timestamp("2026-12-13T10:00:00Z")
    changed = live_sample.copy(); m = ts > origin
    changed.loc[m, "temp"] += 8; changed.loc[m, "humidity"] = 20; changed.loc[m, "wind_speed"] += 15
    a = mlf.predict_24h(live_sample, bundle, origin=origin)["frame"]
    b = mlf.predict_24h(changed, bundle, origin=origin)["frame"]
    cols = [c for c in a.columns if c not in ("forecast_time", "source")]
    assert m.sum() > 0 and np.allclose(a[cols], b[cols])


def test_forecast_responds_to_history(bundle, live_sample):
    ts = pd.to_datetime(live_sample.timestamp, utc=True); origin = pd.Timestamp("2026-12-13T10:00:00Z")
    changed = live_sample.copy(); changed.loc[ts <= origin, "temp"] += 5
    a = mlf.predict_24h(live_sample, bundle, origin=origin)["frame"]
    b = mlf.predict_24h(changed, bundle, origin=origin)["frame"]
    assert not np.allclose(a.temp, b.temp)


def test_future_rows_in_live_frame_are_not_used_as_history(bundle, live_sample):
    """A provider forecast appended after 'now' must not change the ML forecast."""
    future = make_history(30, end="2026-12-14T19:00:00Z", temp=-20.0)
    future = future[future.timestamp > pd.Timestamp("2026-12-13T13:00:00Z")]
    combined = pd.concat([live_sample.assign(timestamp=pd.to_datetime(live_sample.timestamp, utc=True)), future])
    a = mlf.predict_24h(live_sample, bundle, now=LIVE_NOW)["frame"]
    b = mlf.predict_24h(combined, bundle, now=LIVE_NOW)["frame"]
    assert np.allclose(a.temp, b.temp)


def test_stale_data_is_rejected(bundle, live_sample):
    with pytest.raises(mlf.StaleDataError):
        mlf.predict_24h(live_sample, bundle, now="2026-12-20T00:00:00Z")


@pytest.mark.parametrize("n", [3, 10, 24])
def test_insufficient_history_is_rejected(bundle, n):
    with pytest.raises(mlf.InsufficientHistoryError):
        mlf.predict_24h(make_history(n), bundle, now="2026-12-13T13:20:00Z")


def test_missing_required_column_is_rejected(bundle, history):
    with pytest.raises(mlf.InsufficientHistoryError, match="missing columns"):
        mlf.predict_24h(history.drop(columns=["humidity"]), bundle, now="2026-12-13T13:20:00Z")


def test_empty_history_is_rejected(bundle):
    with pytest.raises(mlf.InsufficientHistoryError):
        mlf.predict_24h(pd.DataFrame(columns=["timestamp"]), bundle)


def test_short_gap_is_repaired_but_long_gap_fails(bundle, history):
    short = history.copy(); short.loc[60:61, ["temp", "humidity"]] = np.nan
    assert len(mlf.predict_24h(short, bundle, now="2026-12-13T13:20:00Z")["frame"]) == 24
    long_gap = history.copy(); long_gap.loc[55:70, "temp"] = np.nan
    with pytest.raises(mlf.InsufficientHistoryError):
        mlf.predict_24h(long_gap, bundle, now="2026-12-13T13:20:00Z")


def test_implausible_values_are_not_fed_to_models(bundle, history):
    bad = history.copy(); bad.loc[40:80, "temp"] = 500.0  # whole recent window invalid
    with pytest.raises(mlf.InsufficientHistoryError):
        mlf.predict_24h(bad, bundle, now="2026-12-13T13:20:00Z")


def test_wind_direction_is_circular_degrees(bundle, history):
    f = mlf.predict_24h(history.assign(wind_direction=355.0), bundle, now="2026-12-13T13:20:00Z")["frame"]
    d = f.wind_direction
    assert ((d >= 0) & (d < 360)).all()
    near_north = ((d > 300) | (d < 60)).mean()
    assert near_north > 0.5  # predictions stay around north instead of averaging to ~180


def _provider_live(history, origin):
    fut = make_history(24, end=(origin + pd.Timedelta(hours=24)).isoformat(), temp=33.0)
    return pd.concat([history, fut], ignore_index=True)


def test_provider_forecast_is_labelled_and_separate(history):
    origin = history.timestamp.iloc[-1]
    p = extract_provider_forecast(_provider_live(history, origin), origin)
    assert len(p) == 24 and (p.source == "open_meteo_forecast").all() and (p.temp == 33.0).all()


def test_provider_forecast_incomplete_horizon_raises(history):
    with pytest.raises(ValueError, match="24-hour"):
        extract_provider_forecast(history, history.timestamp.iloc[-1])


def test_pipeline_returns_ml_and_provider_separately(bundle, history):
    origin = history.timestamp.iloc[-1]
    res = run_forecasts(now=origin + pd.Timedelta(minutes=20), live_df=_provider_live(history, origin), bundle=bundle,
                        aqi_status={"observed": {"available": False}})
    assert res["ml"]["frame"].source.eq("ml_model").all() and res["provider"].source.eq("open_meteo_forecast").all()
    assert res["errors"] == [] and res["current"]["temp"] == pytest.approx(history.temp.iloc[-1])
    rows = result_to_rows(res)
    assert set(rows.source) == {"ml_model", "open_meteo_forecast"}


def test_pipeline_survives_missing_model_bundle(history, monkeypatch):
    monkeypatch.setattr(mlf, "load_bundle", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no bundle")))
    origin = history.timestamp.iloc[-1]
    res = run_forecasts(now=origin + pd.Timedelta(minutes=20), live_df=_provider_live(history, origin),
                        aqi_status={"observed": {"available": False}})
    assert res["ml"] is None and res["provider"] is not None
    assert any("ML forecast unavailable" in e for e in res["errors"])


def test_pipeline_with_unusable_history_still_returns_something(bundle):
    res = run_forecasts(now="2026-12-13T13:20:00Z", live_df=make_history(5), bundle=bundle, aqi_status={"observed": {"available": False}})
    assert res["ml"] is None and res["errors"]


def test_incomplete_newest_hours_anchor_forecast_at_last_complete_hour(bundle, history):
    """Live APIs often return nulls for the most recent hour(s); the origin must move back."""
    h = history.copy()
    h.loc[h.index[-2:], ["temp", "humidity", "wind_speed"]] = np.nan
    res = mlf.predict_24h(h, bundle, now="2026-12-13T13:20:00Z")
    expected_origin = history.timestamp.iloc[-3]
    assert pd.Timestamp(res["meta"]["origin"]) == expected_origin
    assert res["frame"].forecast_time.iloc[0] == expected_origin + pd.Timedelta(hours=1)
    assert not res["frame"].drop(columns=["forecast_time", "source"]).isna().any().any()
