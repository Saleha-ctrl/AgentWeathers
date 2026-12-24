"""ML (and baseline) 24-hour hourly forecasts from the saved model bundle.

Inputs are *observed history only* (timestamps <= forecast origin). Future
values returned by a weather provider are never used as model inputs.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import HORIZONS, MODEL_BUNDLE_PATH, WEATHER_MAX_AGE_HOURS
from src.features.preprocessing import REQUIRED_RAW, create_weather_features
from src.ingestion.validation import DataValidationError, clean_weather_frame, fill_short_gaps
from src.training import forecast_models as fm
from src.utils.timeseries import normalize_timestamps
from src.utils.wind import sincos_to_direction

logger = logging.getLogger(__name__)
SUPPORTED_SCHEMA = 2
VARIABLES = fm.SCALAR_VARS + ["wind_direction"]
MIN_HISTORY_HOURS = 25  # 24 h lags/rolling + the origin row


class InsufficientHistoryError(ValueError):
    """History is too short, has gaps, or is missing required variables."""


class StaleDataError(InsufficientHistoryError):
    """Newest observation is older than the allowed freshness window."""


def load_bundle(path: Path | str = MODEL_BUNDLE_PATH) -> dict:
    """Load and validate the trained model bundle."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}. Run: python -m src.training.model_comparison")
    bundle = joblib.load(path)
    if bundle.get("schema_version") != SUPPORTED_SCHEMA:
        raise ValueError(f"Unsupported bundle schema {bundle.get('schema_version')} "
                         f"(expected {SUPPORTED_SCHEMA}); retrain with model_comparison.")
    for key in ("feature_columns", "selected_models", "models", "climatology"):
        if key not in bundle:
            raise ValueError(f"Bundle missing key '{key}'")
    for group in fm.GROUPS:
        name = bundle["selected_models"].get(group)
        if name in fm.LEARNED and name not in bundle["models"].get(group, {}):
            raise ValueError(f"Bundle lacks fitted '{name}' for {group}")
    return bundle


def prepare_history(history: pd.DataFrame, origin=None, now=None,
                    max_age_hours: float = WEATHER_MAX_AGE_HOURS):
    """Clean observations and truncate to ``<= origin``; return (frame, origin)."""
    if history is None or history.empty:
        raise InsufficientHistoryError("No weather history supplied")
    missing_cols = [c for c in REQUIRED_RAW if c not in history]
    if missing_cols:
        raise InsufficientHistoryError(f"History is missing columns: {missing_cols}")
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    try:
        df = normalize_timestamps(history[["timestamp"] + REQUIRED_RAW])
        df, _ = clean_weather_frame(df)
    except (KeyError, DataValidationError) as exc:
        raise InsufficientHistoryError(str(exc)) from exc
    explicit = origin is not None
    cutoff = pd.Timestamp(origin) if explicit else now.floor("h")
    df = fill_short_gaps(df[df["timestamp"] <= cutoff])
    complete = df.dropna(subset=REQUIRED_RAW)
    if complete.empty:
        raise InsufficientHistoryError("No complete observation rows available")
    origin_ts = complete["timestamp"].iloc[-1]
    if explicit and origin_ts != cutoff:
        raise InsufficientHistoryError(f"No complete observation at requested origin {cutoff}")
    if not explicit and (now - origin_ts) > pd.Timedelta(hours=max_age_hours):
        raise StaleDataError(f"Latest complete observation {origin_ts} is older than {max_age_hours} h")
    df = df[df["timestamp"] <= origin_ts]
    window = df.tail(MIN_HISTORY_HOURS)
    if len(window) < MIN_HISTORY_HOURS or window[REQUIRED_RAW].isna().any().any():
        raise InsufficientHistoryError(
            f"Need {MIN_HISTORY_HOURS} consecutive complete hourly rows ending at {origin_ts}")
    return df, origin_ts


def build_inference_features(history: pd.DataFrame, feature_columns: list[str], origin_ts) -> pd.DataFrame:
    """One-row feature frame with exactly the training columns, in training order."""
    feats = create_weather_features(history)
    row = feats[feats["timestamp"] == origin_ts]
    if row.empty:
        raise InsufficientHistoryError("Origin row missing after feature engineering")
    missing = [c for c in feature_columns if c not in row]
    if missing:
        raise InsufficientHistoryError(f"Features not computable: {missing}")
    X = row[feature_columns].astype(float)
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise InsufficientHistoryError(f"NaN in inference features (insufficient history): {bad[:5]}")
    return X.reset_index(drop=True)


def predict_24h(history: pd.DataFrame, bundle: dict | None = None, origin=None, now=None) -> dict:
    """Produce 24 hourly forecasts (origin+1h ... origin+24h).

    Returns ``{"frame": DataFrame(24 rows), "meta": dict}``. Units: °C, mm, %,
    %, UV index, km/h, degrees (wind_direction in [0, 360)).
    """
    bundle = bundle or load_bundle()
    hist, origin_ts = prepare_history(history, origin=origin, now=now)
    X = build_inference_features(hist, bundle["feature_columns"], origin_ts)
    series_idx = fm.index_by_time(hist)
    origins = pd.DatetimeIndex([origin_ts])

    out = {"forecast_time": [origin_ts + pd.Timedelta(hours=h) for h in HORIZONS], "horizon_hours": HORIZONS}
    for group in fm.GROUPS:
        name = bundle["selected_models"][group]
        if name in fm.BASELINES:
            raw = fm.baseline_predict(name, group, origins, series_idx, bundle["climatology"])
        else:
            raw = bundle["models"][group][name].predict(X)
        pred = fm.postprocess(group, raw)[0]
        if np.isnan(pred).any():
            raise InsufficientHistoryError(f"{group} forecast contains NaN (insufficient history for {name})")
        if group == "wind_direction":
            pred = sincos_to_direction(pred[:24], pred[24:])
        out[group] = pred
    frame = pd.DataFrame(out)
    frame["source"] = "ml_model"
    meta = {"origin": origin_ts.isoformat(), "generated_at": datetime.now(timezone.utc).isoformat(),
            "models": dict(bundle["selected_models"]), "bundle_created_at": bundle.get("created_at"),
            "training_window": bundle.get("training_window"), "test_metrics": bundle.get("test_metrics"),
            "kind": "ML-generated (trained on past observations; not a numerical weather prediction)"}
    return {"frame": frame, "meta": meta}


if __name__ == "__main__":
    from src.config import setup_logging
    from src.ingestion.live_data import fetch_live_weather_data
    setup_logging()
    result = predict_24h(fetch_live_weather_data())
    print(result["frame"].round(2).to_string(index=False))
