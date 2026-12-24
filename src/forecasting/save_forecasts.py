"""Run the forecast pipeline and append results to the forecast log."""
from __future__ import annotations

import logging

import pandas as pd

from src.config import FORECAST_LOG_PATH
from src.forecasting.forecast_pipeline import run_forecasts
from src.monitoring.performance import LOG_COLUMNS, append_forecast_log, forecast_run_to_rows

logger = logging.getLogger(__name__)


def result_to_rows(result: dict) -> pd.DataFrame:
    gen, origin = result["generated_at"], result["origin"]
    parts = []
    if result.get("ml"):
        ml = result["ml"]
        parts.append(forecast_run_to_rows(ml["frame"], gen, origin, "ml_model", ml["meta"]["models"]))
    if result.get("provider") is not None:
        parts.append(forecast_run_to_rows(result["provider"], gen, origin, "open_meteo_forecast"))
    aqi = result.get("aqi") or {}
    obs = aqi.get("observed", {})
    if obs.get("available"):
        parts.append(pd.DataFrame([{"generated_at": gen, "origin": origin, "forecast_time": obs["timestamp"],
                                    "horizon_hours": 0, "metric": "aqi", "value": obs["value"],
                                    "source": "paqi_observed", "model": "",
                                    "status": "fresh" if obs["fresh"] else "stale"}], columns=LOG_COLUMNS))
    mod = aqi.get("modeled_forecast", {})
    if mod.get("available"):
        o = pd.Timestamp(origin)
        parts.append(pd.DataFrame([{"generated_at": gen, "origin": origin, "forecast_time": v["forecast_time"],
                                    "horizon_hours": int((pd.Timestamp(v["forecast_time"]) - o) / pd.Timedelta(hours=1)),
                                    "metric": "aqi", "value": v["aqi"], "source": "cams_modeled_estimate",
                                    "model": "CAMS via Open-Meteo", "status": "modeled_not_observed"}
                                   for v in mod["values"]], columns=LOG_COLUMNS))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LOG_COLUMNS)


def save_forecasts(result: dict | None = None) -> pd.DataFrame:
    result = result or run_forecasts()
    rows = result_to_rows(result)
    if rows.empty:
        logger.warning("No forecast rows to save; errors: %s", result.get("errors"))
        return rows
    append_forecast_log(rows)
    print(f"Appended {len(rows)} rows to {FORECAST_LOG_PATH}")
    return rows


if __name__ == "__main__":
    from src.config import setup_logging
    setup_logging()
    save_forecasts()
