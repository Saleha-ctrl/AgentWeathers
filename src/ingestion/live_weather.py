"""Live Open-Meteo hourly data: recent past plus provider forecast (UTC)."""
from __future__ import annotations

import logging

import pandas as pd

from src.config import LATITUDE, LONGITUDE
from src.ingestion.http import get_json
from src.ingestion.validation import OPEN_METEO_FIELD_MAP, clean_weather_frame, open_meteo_payload_to_frame

logger = logging.getLogger(__name__)
BASE_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_live_weather(past_days: int = 2, forecast_days: int = 2) -> dict:
    """Fetch raw JSON (past ``past_days`` + ``forecast_days`` of hourly data)."""
    params = {"latitude": LATITUDE, "longitude": LONGITUDE,
              "hourly": list(OPEN_METEO_FIELD_MAP), "past_days": past_days,
              "forecast_days": forecast_days, "timezone": "UTC"}
    return get_json(BASE_URL, params)


def process_live_weather(payload: dict) -> pd.DataFrame:
    """Validate and convert a live payload to a cleaned hourly frame."""
    df = open_meteo_payload_to_frame(payload)
    df, report = clean_weather_frame(df)
    logger.info("Live weather: %d rows, missing=%s", report["rows"], report["missing"])
    return df


if __name__ == "__main__":
    from src.config import setup_logging
    setup_logging()
    frame = process_live_weather(fetch_live_weather())
    print(frame.tail(10))
