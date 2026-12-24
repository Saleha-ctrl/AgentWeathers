"""MODELED air quality from the Open-Meteo Air Quality API (CAMS model).

Values here are numerical-model estimates, NOT sensor observations, and can
differ substantially from ground monitors such as PAQI. They are always
labelled ``modeled_estimate`` and are never used as training labels.
"""
from __future__ import annotations

import pandas as pd

from src.config import LATITUDE, LONGITUDE
from src.ingestion.http import get_json
from src.ingestion.validation import DataValidationError
from src.utils.timeseries import normalize_timestamps

BASE_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def fetch_modeled_air_quality(forecast_days: int = 2, past_days: int = 0) -> pd.DataFrame:
    payload = get_json(BASE_URL, {"latitude": LATITUDE, "longitude": LONGITUDE,
                                  "hourly": ["pm2_5", "us_aqi"], "forecast_days": forecast_days,
                                  "past_days": past_days, "timezone": "UTC"})
    return parse_modeled_air_quality(payload)


def parse_modeled_air_quality(payload: dict) -> pd.DataFrame:
    hourly = (payload or {}).get("hourly")
    if not hourly or not hourly.get("time"):
        raise DataValidationError("Air-quality response has no hourly data")
    n = len(hourly["time"])
    data = {"timestamp": hourly["time"]}
    for api, col in (("pm2_5", "pm25"), ("us_aqi", "aqi")):
        vals = hourly.get(api)
        if vals is None or len(vals) != n:
            raise DataValidationError(f"Air-quality field '{api}' missing or wrong length")
        data[col] = pd.to_numeric(pd.Series(vals), errors="coerce")
    df = normalize_timestamps(pd.DataFrame(data))
    df.loc[(df["aqi"] < 0) | (df["aqi"] > 1000), "aqi"] = float("nan")
    df["source"] = "modeled_estimate"
    return df
