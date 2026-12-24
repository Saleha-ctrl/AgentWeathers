"""Historical *forecast* values (rain probability, UV index) from Open-Meteo.

These are model-forecast values stored by the provider, not observations.
"""
from __future__ import annotations

import argparse
import logging

from src.config import HISTORICAL_END, HISTORICAL_START, LATITUDE, LONGITUDE, RAW_DIR, setup_logging
from src.ingestion.http import get_json
from src.ingestion.validation import clean_weather_frame, open_meteo_payload_to_frame

logger = logging.getLogger(__name__)
BASE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def fetch_historical_forecast(start: str = HISTORICAL_START, end: str = HISTORICAL_END):
    params = {"latitude": LATITUDE, "longitude": LONGITUDE, "start_date": start,
              "end_date": end, "hourly": ["precipitation_probability", "uv_index"],
              "timezone": "UTC"}
    payload = get_json(BASE_URL, params)
    df = open_meteo_payload_to_frame(payload)
    df, _ = clean_weather_frame(df)
    return df[["timestamp", "rain_probability", "uv_index"]]


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default=HISTORICAL_START)
    ap.add_argument("--end", default=HISTORICAL_END)
    args = ap.parse_args()
    df = fetch_historical_forecast(args.start, args.end)
    out = RAW_DIR / "historical_forecast_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}\n{df.isna().sum()}")


if __name__ == "__main__":
    main()
