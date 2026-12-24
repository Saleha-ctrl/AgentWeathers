"""Observed air quality for Lahore from the PAQI / Hawanama API.

These are ground-sensor *observations* (``avg_aqi``, ``avg_pm25``). They are
never merged with weather data by timestamp unless timestamps truly overlap.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.config import AQI_ARCHIVE_PATH, RAW_DIR, setup_logging
from src.ingestion.http import get_json
from src.ingestion.validation import DataValidationError, validate_aqi_frame
from src.utils.timeseries import normalize_timestamps

logger = logging.getLogger(__name__)
BASE_URL = "https://hawanama-152782825429.asia-south1.run.app/api/v1/cities/lahore/historical"


def fetch_historical_data(hours: int = 48) -> dict:
    return get_json(BASE_URL, {"hours": hours})


def process_air_quality(data: dict) -> pd.DataFrame:
    """Convert a PAQI payload to a validated, UTC-normalised frame."""
    readings = (data or {}).get("readings") or []
    records = []
    for r in readings:
        if "timestamp" not in r:
            continue
        records.append({"timestamp": r["timestamp"], "pm25": r.get("avg_pm25"),
                        "aqi": r.get("avg_aqi"), "temperature": r.get("avg_temp"),
                        "humidity": r.get("avg_humidity")})
    if not records:
        raise DataValidationError("PAQI API returned no readings.")
    df = normalize_timestamps(pd.DataFrame(records))
    return validate_aqi_frame(df)


def save_air_quality(df: pd.DataFrame) -> None:
    out = RAW_DIR / "paqi_lahore_historical.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} readings to {out}")


def archive_observations(df: pd.DataFrame, path=AQI_ARCHIVE_PATH) -> pd.DataFrame:
    """Append observations to the persistent archive (de-duplicated by timestamp).

    The archive is what will eventually make supervised AQI training possible.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = normalize_timestamps(pd.read_csv(path))
        df = pd.concat([old, df], ignore_index=True)
    merged = normalize_timestamps(df)
    merged.to_csv(path, index=False)
    logger.info("AQI archive now holds %d observations", len(merged))
    return merged


if __name__ == "__main__":
    setup_logging()
    frame = process_air_quality(fetch_historical_data(hours=48))
    print(f"Rows: {len(frame)}  {frame.timestamp.min()} -> {frame.timestamp.max()}")
    save_air_quality(frame)
    archive_observations(frame)
