"""Shared fixtures. No test touches the network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_BUNDLE_PATH, PROCESSED_DIR, PROJECT_ROOT

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "live_weather_sample.csv"
LIVE_NOW = "2026-12-13T13:30:00Z"  # 'now' matching the stored real capture


def make_history(n: int = 72, end: str = "2026-12-13T13:00:00Z", **overrides) -> pd.DataFrame:
    """SYNTHETIC hourly weather used only to test code paths (never as evidence of skill)."""
    ts = pd.date_range(end=pd.Timestamp(end), periods=n, freq="h", tz="UTC")
    h = ts.hour.to_numpy()
    df = pd.DataFrame({
        "timestamp": ts, "temp": 20 + 6 * np.sin((h - 9) / 24 * 2 * np.pi),
        "humidity": 60 - 15 * np.sin((h - 9) / 24 * 2 * np.pi), "precipitation": 0.0,
        "rain_probability": 10.0, "uv_index": np.clip(5 * np.sin((h - 6) / 12 * np.pi), 0, None),
        "wind_speed": 6 + np.sin(h / 24 * 2 * np.pi), "wind_direction": (200 + 5 * h) % 360})
    for k, v in overrides.items():
        df[k] = v
    return df


@pytest.fixture(scope="session", autouse=True)
def processed_data():
    """Processed datasets are git-ignored; build them from the tracked raw data if absent."""
    if not (PROCESSED_DIR / "train.csv").exists() or "temp_target_h01" not in pd.read_csv(PROCESSED_DIR / "train.csv", nrows=1):
        from src.features.preprocessing import main
        main()


@pytest.fixture(scope="session")
def bundle():
    if not MODEL_BUNDLE_PATH.exists():
        pytest.skip("model bundle missing; run python -m src.training.model_comparison")
    from src.forecasting.ml_forecast import load_bundle
    return load_bundle()


@pytest.fixture()
def live_sample() -> pd.DataFrame:
    """Real live-API capture (11-13 Dec 2026, weather columns only)."""
    return pd.read_csv(FIXTURE)


@pytest.fixture()
def history() -> pd.DataFrame:
    return make_history()
