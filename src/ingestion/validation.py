"""Validation, cleaning and freshness checks for ingested data."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import VALID_RANGES
from src.utils.timeseries import continuity_report, hours_since, normalize_timestamps

logger = logging.getLogger(__name__)

WEATHER_COLUMNS = ["temp", "humidity", "precipitation", "rain_probability",
                   "uv_index", "wind_speed", "wind_direction"]

OPEN_METEO_FIELD_MAP = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "humidity",
    "precipitation": "precipitation",
    "precipitation_probability": "rain_probability",
    "uv_index": "uv_index",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}


class DataValidationError(ValueError):
    """Raised when an API payload or frame is unusable."""


def open_meteo_payload_to_frame(payload: dict, field_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Validate an Open-Meteo ``hourly`` payload and convert it to a frame.

    Raises ``DataValidationError`` if the structure is missing/inconsistent.
    """
    field_map = field_map or OPEN_METEO_FIELD_MAP
    if not isinstance(payload, dict) or "hourly" not in payload:
        raise DataValidationError("Open-Meteo response has no 'hourly' section")
    hourly = payload["hourly"]
    times = hourly.get("time")
    if not times:
        raise DataValidationError("Open-Meteo response has an empty time axis")
    data = {"timestamp": times}
    for api_name, col in field_map.items():
        if api_name not in hourly:
            continue
        values = hourly[api_name]
        if len(values) != len(times):
            raise DataValidationError(
                f"Field '{api_name}' has {len(values)} values for {len(times)} timestamps")
        data[col] = values
    if len(data) == 1:
        raise DataValidationError("None of the expected hourly fields were returned")
    df = pd.DataFrame(data)
    for col in df.columns.drop("timestamp"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return normalize_timestamps(df)


def clean_weather_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Null out physically implausible values; return (frame, report).

    Out-of-range values become NaN (never clipped). Wind direction of exactly
    360 is wrapped to 0.
    """
    out = df.copy()
    report: dict = {"rows": len(out), "out_of_range": {}, "missing": {}}
    if "wind_direction" in out:
        out["wind_direction"] = out["wind_direction"] % 360
    for col, (lo, hi) in VALID_RANGES.items():
        if col not in out:
            continue
        bad = (out[col] < lo) | (out[col] > hi)
        if col == "wind_direction":
            bad = (out[col] < 0) | (out[col] >= 360)
        n_bad = int(bad.sum())
        if n_bad:
            report["out_of_range"][col] = n_bad
            logger.warning("%s: %d out-of-range values set to NaN", col, n_bad)
            out.loc[bad, col] = np.nan
    report["missing"] = {c: int(out[c].isna().sum()) for c in out.columns if c != "timestamp"}
    report["continuity"] = continuity_report(out["timestamp"])
    return out, report


def fill_short_gaps(df: pd.DataFrame, limit: int = 3) -> pd.DataFrame:
    """Interpolate gaps of at most ``limit`` hours on a regular hourly grid.

    Precipitation is never interpolated (it is event-like). Wind direction is
    interpolated through sin/cos so that 359 -> 1 degrees behaves correctly.
    Longer gaps are left as NaN.
    """
    from src.utils.timeseries import to_regular_hourly
    from src.utils.wind import direction_to_sincos, sincos_to_direction

    out = to_regular_hourly(df).set_index("timestamp")
    for col in ["temp", "humidity", "uv_index", "wind_speed", "rain_probability"]:
        if col in out:
            out[col] = out[col].interpolate(method="time", limit=limit, limit_area="inside")
    if "wind_direction" in out:
        s, c = direction_to_sincos(out["wind_direction"])
        s = pd.Series(s, index=out.index).interpolate(method="time", limit=limit, limit_area="inside")
        c = pd.Series(c, index=out.index).interpolate(method="time", limit=limit, limit_area="inside")
        filled = pd.Series(sincos_to_direction(s, c), index=out.index)
        out["wind_direction"] = out["wind_direction"].where(out["wind_direction"].notna(),
                                                           filled.where(s.notna() & c.notna()))
    return out.reset_index()


def check_freshness(latest_timestamp, max_age_hours: float, now: pd.Timestamp | None = None) -> dict:
    """Return freshness info for the newest observation."""
    if latest_timestamp is None or pd.isna(latest_timestamp):
        return {"latest": None, "age_hours": None, "is_fresh": False}
    age = hours_since(latest_timestamp, now)
    return {"latest": pd.Timestamp(latest_timestamp).isoformat(),
            "age_hours": round(age, 2),
            "is_fresh": bool(-0.01 <= age <= max_age_hours)}


def validate_aqi_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate observed-AQI readings (aqi 0-1000, pm25 0-2000)."""
    if df is None or df.empty:
        raise DataValidationError("No AQI readings supplied")
    out = df.copy()
    for col, hi in (("aqi", 1000), ("pm25", 2000)):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out.loc[(out[col] < 0) | (out[col] > hi), col] = np.nan
    if "aqi" not in out or out["aqi"].notna().sum() == 0:
        raise DataValidationError("AQI readings contain no valid 'aqi' values")
    return out
