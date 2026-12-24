"""Deterministic report facts and text (always available, no LLM needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.aqi.categories import aqi_category
from src.utils.wind import degrees_to_compass, sincos_to_direction

LOCAL_TZ = "Asia/Karachi"
SOURCE_LABELS = {"ml": "ML model forecast (trained on past observations)",
                 "provider": "Open-Meteo provider forecast (numerical weather prediction)"}


def _local(ts) -> str:
    return pd.Timestamp(ts).tz_convert(LOCAL_TZ).strftime("%H:%M")


def summarize_forecast(records: list[dict]) -> dict:
    """Min/max/total statistics for a 24-hour record list."""
    df = pd.DataFrame(records)
    def at(col, fn):
        i = df[col].idxmax() if fn == "max" else df[col].idxmin()
        return float(df.loc[i, col]), _local(df.loc[i, "forecast_time"])
    sin = np.sin(np.deg2rad(df["wind_direction"])).mean()
    cos = np.cos(np.deg2rad(df["wind_direction"])).mean()
    prevailing = float(sincos_to_direction(sin, cos))
    tmax, tmax_t = at("temp", "max"); tmin, tmin_t = at("temp", "min")
    pp, pp_t = at("rain_probability", "max"); uv, uv_t = at("uv_index", "max"); ws, ws_t = at("wind_speed", "max")
    return {"temp_max": tmax, "temp_max_time": tmax_t, "temp_min": tmin, "temp_min_time": tmin_t,
            "precip_total": float(df["precipitation"].sum()), "rain_prob_max": pp, "rain_prob_max_time": pp_t,
            "humidity_min": float(df["humidity"].min()), "humidity_max": float(df["humidity"].max()),
            "uv_max": uv, "uv_max_time": uv_t, "wind_max": ws, "wind_max_time": ws_t,
            "wind_prevailing_deg": prevailing, "wind_prevailing_compass": degrees_to_compass(prevailing)}


def aqi_lines(aqi: dict | None) -> list[str]:
    aqi = aqi or {}
    obs = aqi.get("observed") or {}
    lines = []
    if obs.get("available"):
        tag = "fresh" if obs.get("fresh") else f"STALE ({obs.get('age_hours')} hours old)"
        lines.append(f"Observed AQI (sensor measurement, {tag}): {obs['value']:.0f}, {obs['category']}")
    else:
        lines.append("Observed AQI: unavailable")
    mod = aqi.get("modeled_forecast") or {}
    if mod.get("available"):
        vals = [v["aqi"] for v in mod["values"]]
        lines.append(f"Modeled AQI estimate for next 24 hours (CAMS model, not measured): "
                     f"{min(vals):.0f} to {max(vals):.0f}, worst category {aqi_category(max(vals))}")
    else:
        lines.append("Modeled AQI forecast: unavailable")
    lines.append("No trained AQI forecasting model is in use (insufficient observed AQI history).")
    return lines


def build_facts(primary: str | None, forecast: dict, alerts: list[dict], aqi: dict | None,
                drift: dict | None, selection_reason: str = "") -> tuple[dict, str]:
    """Return (facts dict, facts text). The text is the only thing the LLM sees."""
    lines = []
    facts: dict = {"primary_source": primary}
    if primary and forecast.get(primary):
        s = summarize_forecast(forecast[primary]); facts["summary"] = s
        lines += [f"Forecast source: {SOURCE_LABELS[primary]}",
                  f"Temperature: low {s['temp_min']:.1f} °C at {s['temp_min_time']}, high {s['temp_max']:.1f} °C at {s['temp_max_time']} (local time, PKT)",
                  f"Rain: maximum probability {s['rain_prob_max']:.0f} % at {s['rain_prob_max_time']}, total precipitation {s['precip_total']:.1f} mm",
                  f"Humidity: {s['humidity_min']:.0f} % to {s['humidity_max']:.0f} %",
                  f"UV index: peak {s['uv_max']:.1f} at {s['uv_max_time']}",
                  f"Wind: up to {s['wind_max']:.0f} km/h at {s['wind_max_time']}, prevailing from {s['wind_prevailing_compass']} ({s['wind_prevailing_deg']:.0f}°)"]
    else:
        lines.append("Weather forecast: unavailable (no valid forecast source).")
    lines += aqi_lines(aqi)
    if alerts:
        lines.append("Alerts: " + "; ".join(f"[{a['level']}] {a['message']} (source: {a['source']})" for a in alerts))
    else:
        lines.append("Alerts: none")
    if drift and drift.get("input", {}).get("status") in ("drift", "moderate"):
        lines.append(f"Reliability caveat: {drift['input']['message']}")
    if selection_reason:
        lines.append(f"Source selection: {selection_reason}")
    return facts, "\n".join(lines)
