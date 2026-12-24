"""Fetch weather and air-quality independently (never inner-joined)."""
from __future__ import annotations

import logging

from src.config import LIVE_DIR, setup_logging
from src.ingestion.live_weather import fetch_live_weather, process_live_weather
from src.ingestion.paqi import fetch_historical_data, process_air_quality

logger = logging.getLogger(__name__)


def fetch_live_weather_data():
    return process_live_weather(fetch_live_weather())


def fetch_live_air_quality():
    """Observed AQI frame, or ``None`` if the provider is unavailable.

    Weather forecasting must keep working when the AQI source is down.
    """
    try:
        return process_air_quality(fetch_historical_data(hours=48))
    except Exception as exc:  # noqa: BLE001 - deliberately broad: AQI is optional
        logger.warning("Air-quality source unavailable: %s", exc)
        return None


if __name__ == "__main__":
    setup_logging()
    df = fetch_live_weather_data()
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    out = LIVE_DIR / "live_weather.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} weather rows to {out}")
