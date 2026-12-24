"""Threshold-based alert generation (pure functions; thresholds are configurable)."""
from __future__ import annotations

from src.aqi.categories import aqi_category
from src.config import load_alert_thresholds


def _alert(level, kind, message, source, **extra) -> dict:
    return {"level": level, "type": kind, "message": message, "source": source, **extra}


def weather_alerts(records: list[dict], source: str, th: dict) -> list[dict]:
    """Alerts for a 24-hour list of forecast records from one source."""
    out: list[dict] = []
    if not records:
        return out

    def peak(key, fn=max):
        vals = [(r[key], r["forecast_time"]) for r in records if r.get(key) is not None]
        return fn(vals, key=lambda x: x[0]) if vals else (None, None)

    t_max, t_at = peak("temp")
    if t_max is not None:
        if t_max >= th["heat_severe_c"]:
            out.append(_alert("severe", "extreme_heat", f"Extreme heat: up to {t_max:.1f} °C", source, value=t_max, at=t_at))
        elif t_max >= th["heat_warning_c"]:
            out.append(_alert("warning", "heat", f"High temperature: up to {t_max:.1f} °C", source, value=t_max, at=t_at))
    t_min, t_at = peak("temp", min)
    if t_min is not None and t_min <= th["cold_warning_c"]:
        out.append(_alert("warning", "cold", f"Very low temperature: down to {t_min:.1f} °C", source, value=t_min, at=t_at))
    p_max, p_at = peak("rain_probability")
    if p_max is not None and p_max >= th["rain_probability_warning_pct"]:
        out.append(_alert("warning", "rain_probability", f"High rain probability: up to {p_max:.0f}%", source, value=p_max, at=p_at))
    pr_max, pr_at = peak("precipitation")
    total = sum(r["precipitation"] for r in records if r.get("precipitation") is not None)
    if (pr_max is not None and pr_max >= th["heavy_rain_hourly_mm"]) or total >= th["heavy_rain_24h_total_mm"]:
        out.append(_alert("severe", "heavy_rain", f"Heavy rain possible: peak {pr_max:.1f} mm/h, 24 h total {total:.1f} mm",
                          source, value=total, at=pr_at))
    w_max, w_at = peak("wind_speed")
    if w_max is not None:
        if w_max >= th["wind_severe_kmh"]:
            out.append(_alert("severe", "strong_wind", f"Severe wind: up to {w_max:.0f} km/h", source, value=w_max, at=w_at))
        elif w_max >= th["wind_warning_kmh"]:
            out.append(_alert("warning", "wind", f"Strong wind: up to {w_max:.0f} km/h", source, value=w_max, at=w_at))
    u_max, u_at = peak("uv_index")
    if u_max is not None:
        if u_max >= th["uv_severe"]:
            out.append(_alert("severe", "uv", f"Extreme UV index: up to {u_max:.1f}", source, value=u_max, at=u_at))
        elif u_max >= th["uv_warning"]:
            out.append(_alert("warning", "uv", f"Very high UV index: up to {u_max:.1f}", source, value=u_max, at=u_at))
    return out


def aqi_alerts(aqi: dict | None, th: dict) -> list[dict]:
    """Alerts from observed AQI (if fresh) and modeled AQI (labelled as estimate)."""
    out: list[dict] = []
    aqi = aqi or {}

    def level_for(v):
        if v >= th["aqi_very_unhealthy"]:
            return "severe"
        if v >= th["aqi_unhealthy"]:
            return "warning"
        if v >= th["aqi_unhealthy_sensitive"]:
            return "info"
        return None

    obs = aqi.get("observed") or {}
    if obs.get("available"):
        lvl = level_for(obs["value"])
        if lvl and obs.get("fresh"):
            out.append(_alert(lvl, "aqi_observed", f"Observed AQI {obs['value']:.0f} ({aqi_category(obs['value'])})",
                              "paqi_observed", value=obs["value"], at=obs.get("timestamp")))
        elif lvl:
            out.append(_alert("info", "aqi_stale", f"Last observed AQI was {obs['value']:.0f} but is stale "
                              f"({obs.get('age_hours')} h old)", "paqi_observed", value=obs["value"], at=obs.get("timestamp")))
    else:
        out.append(_alert("info", "aqi_unavailable", "Observed AQI is unavailable.", "paqi_observed"))
    mod = aqi.get("modeled_forecast") or {}
    if mod.get("available"):
        worst = max(mod["values"], key=lambda v: v["aqi"])
        lvl = level_for(worst["aqi"])
        if lvl:
            out.append(_alert(lvl, "aqi_modeled", f"Modeled AQI estimate reaches {worst['aqi']:.0f} "
                              f"({aqi_category(worst['aqi'])}); this is a model estimate, not a measurement",
                              "cams_modeled_estimate", value=worst["aqi"], at=worst["forecast_time"]))
    return out


def generate_alerts(forecast: dict, aqi: dict | None, thresholds: dict | None = None) -> list[dict]:
    """Alerts from every valid weather source plus AQI, each tagged with its source."""
    th = {**load_alert_thresholds(), **(thresholds or {})}
    out: list[dict] = []
    for source in ("ml", "provider"):
        recs = forecast.get(source)
        if recs and forecast.get("valid", {}).get(source, True):
            out += weather_alerts(recs, {"ml": "ml_model", "provider": "open_meteo_forecast"}[source], th)
    return out + aqi_alerts(aqi, th)
