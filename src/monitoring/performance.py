"""Forecast logging and realised-error evaluation.

Every forecast run is appended to ``data/forecasts/forecast_log.csv``. Once
the forecast hours have passed, later observations are matched to them to
measure the *actual* error of both the ML model and the Open-Meteo forecast.
Until at least ``MIN_PAIRS`` matured pairs exist, no performance claim is made.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import FORECAST_LOG_PATH
from src.utils.timeseries import normalize_timestamps
from src.utils.wind import circular_error

logger = logging.getLogger(__name__)
MIN_PAIRS = 48
LOG_COLUMNS = ["generated_at", "origin", "forecast_time", "horizon_hours", "metric", "value", "source", "model", "status"]
WEATHER_METRICS = ["temp", "precipitation", "rain_probability", "humidity", "uv_index", "wind_speed", "wind_direction"]


def forecast_run_to_rows(frame: pd.DataFrame, generated_at, origin, source: str, models: dict | None = None) -> pd.DataFrame:
    """Long-format rows for one weather forecast frame."""
    rows = []
    for metric in WEATHER_METRICS:
        if metric not in frame:
            continue
        for r in frame[["forecast_time", "horizon_hours", metric]].itertuples(index=False):
            rows.append({"generated_at": generated_at, "origin": origin, "forecast_time": r[0],
                         "horizon_hours": r[1], "metric": metric, "value": r[2], "source": source,
                         "model": (models or {}).get(metric if metric != "temp" else "temp", ""), "status": "forecast"})
    return pd.DataFrame(rows, columns=LOG_COLUMNS)


def append_forecast_log(rows: pd.DataFrame, path=FORECAST_LOG_PATH) -> pd.DataFrame:
    """Append rows, skipping exact duplicates of (origin, forecast_time, metric, source)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        rows = pd.concat([pd.read_csv(path), rows], ignore_index=True)
    # Normalise time columns to one ISO-8601 UTC string form: values read back from CSV are
    # strings while fresh rows hold Timestamps, which would otherwise never compare equal.
    for col in ("generated_at", "origin", "forecast_time"):
        rows[col] = pd.to_datetime(rows[col], utc=True, errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    key = ["origin", "forecast_time", "metric", "source"]
    rows = rows.drop_duplicates(subset=key, keep="last")
    rows.to_csv(path, index=False)
    return rows


def evaluate_matured_forecasts(observations: pd.DataFrame, path=FORECAST_LOG_PATH, min_pairs: int = MIN_PAIRS) -> dict:
    """Realised error of logged forecasts vs later observations."""
    if not path.exists():
        return {"status": "insufficient_reference_data", "matured_pairs": 0,
                "message": "No forecast log yet; run the forecast pipeline on a schedule."}
    log = pd.read_csv(path)
    log = log[log["metric"].isin(WEATHER_METRICS)].copy()
    log["forecast_time"] = pd.to_datetime(log["forecast_time"], utc=True)
    obs = normalize_timestamps(observations).set_index("timestamp")
    obs = obs[obs.index <= pd.Timestamp.now(tz="UTC")]
    rows = []
    for metric in WEATHER_METRICS:
        sub = log[log.metric == metric]
        if sub.empty or metric not in obs:
            continue
        actual = obs[metric].reindex(sub["forecast_time"]).to_numpy()
        sub = sub.assign(actual=actual).dropna(subset=["actual", "value"])
        if sub.empty:
            continue
        err = (circular_error(sub["value"], sub["actual"]) if metric == "wind_direction"
               else np.abs(sub["value"] - sub["actual"]))
        sub = sub.assign(abs_error=err)
        for source, g in sub.groupby("source"):
            rows.append({"metric": metric, "source": source, "pairs": int(len(g)), "mae": float(g.abs_error.mean())})
    pairs = int(sum(r["pairs"] for r in rows))
    if not rows or max(r["pairs"] for r in rows) < min_pairs:
        return {"status": "insufficient_reference_data", "matured_pairs": pairs,
                "message": f"Fewer than {min_pairs} matured forecast/observation pairs per metric; "
                           "no performance or degradation claim is made."}
    return {"status": "evaluated", "matured_pairs": pairs, "results": rows,
            "message": "Realised MAE of logged forecasts versus later observations "
                       "(observations are the forecast endpoint's recent-hour values, not verified station data)."}
