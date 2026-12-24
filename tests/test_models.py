import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_BUNDLE_PATH, PROCESSED_DIR, REPORTS_DIR
from src.forecasting.ml_forecast import SUPPORTED_SCHEMA, load_bundle
from src.training import forecast_models as fm
from src.training.metrics import direction_metrics, regression_metrics
from src.training.model_comparison import choose, evaluate_candidates, load_split, score


def test_bundle_loads_and_has_required_metadata(bundle):
    assert bundle["schema_version"] == SUPPORTED_SCHEMA
    assert set(bundle["selected_models"]) == set(fm.GROUPS)
    assert bundle["training_window"]["rows"] > 0 and "created_at" in bundle
    assert set(bundle["selected_models"].values()) <= set(fm.BASELINES + fm.LEARNED)


def test_bundle_feature_columns_match_processed_features(bundle):
    feats = pd.read_csv(PROCESSED_DIR / "feature_columns.csv")["feature"].tolist()
    assert bundle["feature_columns"] == feats and len(feats) == 56


def test_every_selected_learned_model_is_present_and_predicts(bundle):
    X = bundle["background"][bundle["feature_columns"]].head(5)
    for g, name in bundle["selected_models"].items():
        if name in fm.LEARNED:
            pred = bundle["models"][g][name].predict(X)
            assert pred.shape == (5, 48 if g == "wind_direction" else 24)
            assert np.isfinite(pred).all()


def test_missing_bundle_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="model_comparison"):
        load_bundle(tmp_path / "nope.joblib")


def test_old_schema_bundle_rejected(tmp_path):
    joblib.dump({"schema_version": 1}, tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="schema"):
        load_bundle(tmp_path / "old.joblib")


def test_bundle_missing_selected_model_rejected(bundle, tmp_path):
    broken = dict(bundle); broken["models"] = {g: {} for g in fm.GROUPS}
    if all(n in fm.BASELINES for n in bundle["selected_models"].values()):
        pytest.skip("no learned models selected")
    joblib.dump(broken, tmp_path / "b.joblib")
    with pytest.raises(ValueError, match="lacks fitted"):
        load_bundle(tmp_path / "b.joblib")


def test_group_target_layout():
    assert len(fm.group_target_columns("temp")) == 24
    cols = fm.group_target_columns("wind_direction")
    assert len(cols) == 48 and cols[0].startswith("wind_direction_sin") and cols[24].startswith("wind_direction_cos")


def test_postprocess_enforces_physical_bounds():
    assert fm.postprocess("precipitation", np.array([-1.0, 2.0])).min() == 0
    assert fm.postprocess("humidity", np.array([120.0])).max() == 100
    assert fm.postprocess("rain_probability", np.array([-5.0, 130.0])).tolist() == [0, 100]
    assert fm.postprocess("wind_direction", np.array([2.0, -3.0])).tolist() == [1, -1]


def test_regression_metrics_known_values():
    m = regression_metrics([1, 2, 3], [1, 2, 4])
    assert m["mae"] == pytest.approx(1 / 3) and m["rmse"] == pytest.approx(np.sqrt(1 / 3))
    assert np.isnan(regression_metrics([1, 1, 1], [1, 2, 1])["r2"])  # undefined for constant target


def test_circular_metrics_handle_wraparound():
    h = 24
    true = np.hstack([np.full((1, h), np.sin(np.deg2rad(350))), np.full((1, h), np.cos(np.deg2rad(350)))])
    pred = np.hstack([np.full((1, h), np.sin(np.deg2rad(10))), np.full((1, h), np.cos(np.deg2rad(10)))])
    assert direction_metrics(true, pred)["circular_mae"] == pytest.approx(20.0)


def test_selection_requires_margin_over_baseline():
    base = {"persistence": {"mae": 1.0}, "seasonal_naive_24h": {"mae": 1.2}, "hourly_climatology": {"mae": 3.0}}
    # learned only 1 % better -> baseline kept
    name, _ = choose("temp", {**base, "ridge": {"mae": 0.99}, "random_forest": {"mae": 1.5}})
    assert name == "persistence"
    name, _ = choose("temp", {**base, "ridge": {"mae": 0.80}, "random_forest": {"mae": 1.5}})
    assert name == "ridge"


def test_selection_metric_per_target():
    assert fm.selection_metric("precipitation") == "rmse" and fm.selection_metric("wind_direction") == "circular_mae"
    assert fm.selection_metric("temp") == "mae"


def test_saved_selection_is_reproducible_from_validation_report_only():
    """The stored selection must follow from validation metrics alone (no test data)."""
    val = pd.read_csv(REPORTS_DIR / "weather_model_validation.csv")
    sel = json.loads((REPORTS_DIR / "weather_model_selection.json").read_text())["selected_models"]
    for g in fm.GROUPS:
        sub = val[val.target == g].set_index("model")
        metric = fm.selection_metric(g)
        assert choose(g, {m: {metric: sub.loc[m, metric]} for m in sub.index})[0] == sel[g]


def test_persistence_baseline_is_part_of_the_comparison():
    test = pd.read_csv(REPORTS_DIR / "weather_model_test.csv")
    assert {"persistence", "seasonal_naive_24h", "hourly_climatology", "ridge", "random_forest"} <= set(test.model)


def test_baselines_use_only_past_data():
    idx = pd.date_range("2026-01-01", periods=72, freq="h", tz="UTC")
    s = pd.DataFrame({"timestamp": idx, "temp": np.arange(72.0), "humidity": 50.0, "precipitation": 0.0, "rain_probability": 0.0,
                      "uv_index": 0.0, "wind_speed": 1.0, "wind_direction": 90.0})
    series = fm.index_by_time(s)
    origin = pd.DatetimeIndex([idx[48]])
    pers = fm.baseline_predict("persistence", "temp", origin, series, {})
    seas = fm.baseline_predict("seasonal_naive_24h", "temp", origin, series, {})
    assert (pers == 48).all()
    assert seas[0, 23] == 48 and seas[0, 0] == 25  # h=24 -> now, h=1 -> value at t-23h
    # the baseline for origin 48 must not change if the future (t>48) is altered
    s2 = s.copy(); s2.loc[50:, "temp"] = -999
    assert np.array_equal(seas, fm.baseline_predict("seasonal_naive_24h", "temp", origin, fm.index_by_time(s2), {}))


def test_small_training_run_produces_valid_predictions():
    train, val = load_split("train").head(400), load_split("validation").head(100)
    feats = pd.read_csv(PROCESSED_DIR / "feature_columns.csv")["feature"].tolist()
    from src.features.preprocessing import load_merged_weather
    series = fm.index_by_time(load_merged_weather())
    clim = fm.compute_climatology(series.loc[: train.timestamp.max()])
    preds, fitted, info = evaluate_candidates("temp", train, val, feats, series, clim)
    assert set(preds) == set(fm.BASELINES + fm.LEARNED)
    assert all(p.shape == (100, 24) and np.isfinite(p).all() for p in preds.values())
    sc = score("temp", val[fm.group_target_columns("temp")].to_numpy(), preds["ridge"])
    assert sc["mae"] < 15 and info["ridge_alpha"] in fm.RIDGE_ALPHAS
