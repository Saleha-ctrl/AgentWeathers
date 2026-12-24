"""Live feature generation (same code path as inference)."""
from __future__ import annotations

import logging

import pandas as pd

from src.config import LIVE_DIR, PROCESSED_DIR
from src.forecasting.ml_forecast import build_inference_features, load_bundle, prepare_history

logger = logging.getLogger(__name__)


def create_live_features(live_df: pd.DataFrame | None = None, bundle: dict | None = None, origin=None, now=None):
    """Return the 1-row feature frame (exact training columns) for the latest origin."""
    if live_df is None:
        from src.ingestion.live_data import fetch_live_weather_data
        live_df = fetch_live_weather_data()
    bundle = bundle or load_bundle()
    hist, origin_ts = prepare_history(live_df, origin=origin, now=now)
    X = build_inference_features(hist, bundle["feature_columns"], origin_ts)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X.assign(origin=origin_ts).to_csv(PROCESSED_DIR / "live_features.csv", index=False)
    return X


if __name__ == "__main__":
    print("Latest weather feature row:", create_live_features().shape)
