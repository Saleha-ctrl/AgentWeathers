"""Historical hourly weather from the Open-Meteo archive API (UTC)."""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.config import HISTORICAL_END, HISTORICAL_START, LATITUDE, LONGITUDE, RAW_DIR, setup_logging
from src.ingestion.http import get_json
from src.ingestion.validation import OPEN_METEO_FIELD_MAP, clean_weather_frame, open_meteo_payload_to_frame

logger = logging.getLogger(__name__)
BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
ARCHIVE_FIELDS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                  "wind_speed_10m", "wind_direction_10m"]


def fetch_historical_weather(start: str = HISTORICAL_START, end: str = HISTORICAL_END) -> pd.DataFrame:
    params = {"latitude": LATITUDE, "longitude": LONGITUDE, "start_date": start,
              "end_date": end, "hourly": ARCHIVE_FIELDS, "timezone": "UTC"}
    payload = get_json(BASE_URL, params)
    df = open_meteo_payload_to_frame(payload, {k: v for k, v in OPEN_METEO_FIELD_MAP.items() if k in ARCHIVE_FIELDS})
    df, report = clean_weather_frame(df)
    logger.info("Historical weather report: %s", {k: v for k, v in report.items() if k != "continuity"})
    return df


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default=HISTORICAL_START)
    ap.add_argument("--end", default=HISTORICAL_END)
    args = ap.parse_args()
    df = fetch_historical_weather(args.start, args.end)
    out = RAW_DIR / "historical_weather.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df["rain_probability"] = pd.NA
    df["uv_index"] = pd.NA
    cols = ["timestamp", "temp", "humidity", "precipitation", "rain_probability",
            "uv_index", "wind_speed", "wind_direction"]
    df[cols].to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
