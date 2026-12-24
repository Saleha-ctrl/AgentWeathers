"""End-to-end forecast run.

Produces, side by side and clearly labelled:
  * ``ml``       - our trained/baseline models, 24 hourly steps from observed history
  * ``provider`` - Open-Meteo's own hourly forecast for the same 24 hours
  * ``aqi``      - observed AQI, modeled AQI estimate, and ML-AQI availability
Either forecast may be missing; failures are recorded in ``errors`` rather than
raised, so one broken source never blocks the others.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.aqi.pipeline import get_aqi_status
from src.config import WEATHER_MAX_AGE_HOURS
from src.forecasting import ml_forecast as mlf
from src.forecasting.provider_forecast import extract_provider_forecast
from src.ingestion.validation import check_freshness

logger = logging.getLogger(__name__)
CURRENT_COLUMNS = ["temp", "humidity", "precipitation", "rain_probability", "uv_index", "wind_speed", "wind_direction"]


def run_forecasts(now=None, live_df: pd.DataFrame | None = None, bundle: dict | None = None,
                  aqi_status: dict | None = None) -> dict:
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    errors: list[str] = []
    if live_df is None:
        from src.ingestion.live_data import fetch_live_weather_data
        live_df = fetch_live_weather_data()  # raises if the weather source is down: nothing to forecast from

    result: dict = {"generated_at": now.isoformat(), "ml": None, "provider": None, "errors": errors,
                    "current": None, "origin": None, "history": None}
    try:
        hist, origin = mlf.prepare_history(live_df, now=now)
    except mlf.InsufficientHistoryError as exc:
        errors.append(f"weather history unusable: {exc}")
        hist, origin = None, None
    if origin is None:  # still try to provide the provider forecast
        origin = now.floor("h")
    result["origin"] = origin.isoformat()
    result["freshness"] = {"weather": check_freshness(origin if hist is not None else None, WEATHER_MAX_AGE_HOURS, now)}

    if hist is not None:
        result["history"] = hist.tail(72)
        result["current"] = {c: float(hist.iloc[-1][c]) for c in CURRENT_COLUMNS}
        result["current"]["timestamp"] = origin.isoformat()
        try:
            result["ml"] = mlf.predict_24h(live_df, bundle=bundle, origin=origin, now=now)
        except (mlf.InsufficientHistoryError, FileNotFoundError, ValueError) as exc:
            errors.append(f"ML forecast unavailable: {exc}")
            logger.warning("ML forecast unavailable: %s", exc)
    try:
        result["provider"] = extract_provider_forecast(live_df, origin)
    except ValueError as exc:
        errors.append(f"Provider forecast unavailable: {exc}")
    result["aqi"] = aqi_status if aqi_status is not None else get_aqi_status(now=now)
    return result


if __name__ == "__main__":
    from src.config import setup_logging
    setup_logging()
    out = run_forecasts()
    print("origin:", out["origin"], "| errors:", out["errors"])
    for k in ("ml", "provider"):
        f = out[k]["frame"] if k == "ml" and out[k] else out[k]
        print(f"\n{k} forecast:\n", None if f is None else f.round(1).head(24).to_string(index=False))
    print("\nAQI:", out["aqi"]["observed"])
