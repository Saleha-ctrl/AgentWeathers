"""Forecast retrieved directly from Open-Meteo (NOT produced by our models)."""
from __future__ import annotations

import pandas as pd

from src.config import HORIZONS

VARIABLES = ["temp", "precipitation", "rain_probability", "humidity", "uv_index",
             "wind_speed", "wind_direction"]


def extract_provider_forecast(live_df: pd.DataFrame, origin) -> pd.DataFrame:
    """Rows for origin+1h ... origin+24h from an Open-Meteo live frame.

    Raises ``ValueError`` if the provider did not supply all 24 hours.
    """
    origin = pd.Timestamp(origin)
    wanted = pd.DatetimeIndex([origin + pd.Timedelta(hours=h) for h in HORIZONS])
    df = live_df.set_index("timestamp").reindex(wanted)
    if df[VARIABLES].isna().all(axis=1).any():
        raise ValueError("Open-Meteo forecast does not cover the full 24-hour horizon")
    out = df[VARIABLES].reset_index().rename(columns={"index": "forecast_time"})
    out.insert(1, "horizon_hours", HORIZONS)
    out["source"] = "open_meteo_forecast"
    return out
