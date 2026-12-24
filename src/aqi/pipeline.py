"""AQI status for the dashboard/agents. Three clearly separated products:

1. ``observed``       - latest PAQI sensor reading (ground truth, if fresh).
2. ``modeled_forecast`` - hourly CAMS model estimate via Open-Meteo (NOT observed).
3. ``ml_forecast``    - our supervised model; only if the archive is large enough.
                        At present it is NOT available (see ``readiness``).

Any failure degrades to "unavailable"; it never raises into the weather path.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.aqi.categories import aqi_category
from src.aqi.readiness import assess_readiness, load_observed_aqi
from src.config import AQI_MAX_AGE_HOURS, HORIZON_HOURS
from src.ingestion.validation import check_freshness

logger = logging.getLogger(__name__)


def _observed_block(fetch_observed, now):
    block = {"available": False, "fresh": False, "source": "PAQI/Hawanama ground sensors (observed)"}
    frame, live = None, True
    try:
        frame = fetch_observed()
    except Exception as exc:  # noqa: BLE001 - AQI is optional
        logger.warning("Observed AQI fetch failed: %s", exc)
    if frame is None or len(frame) == 0:
        live = False
        frame = load_observed_aqi()
        if len(frame):
            block["note"] = "Live PAQI fetch failed; using last archived observation."
    if frame is None or len(frame) == 0:
        block["reason"] = "no observed AQI data available"
        return block, None
    latest = frame.sort_values("timestamp").iloc[-1]
    fresh = check_freshness(latest["timestamp"], AQI_MAX_AGE_HOURS, now)
    block.update(available=True, value=float(latest["aqi"]), pm25=None if pd.isna(latest.get("pm25")) else float(latest["pm25"]),
                 timestamp=pd.Timestamp(latest["timestamp"]).isoformat(), age_hours=fresh["age_hours"],
                 fresh=bool(fresh["is_fresh"] and live), category=aqi_category(latest["aqi"]))
    if not block["fresh"]:
        block["reason"] = f"latest observation is {fresh['age_hours']} h old (limit {AQI_MAX_AGE_HOURS} h)" \
            if live else "live AQI source unreachable"
    return block, frame


def _modeled_block(fetch_modeled, now):
    try:
        df = fetch_modeled()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Modeled AQI fetch failed: %s", exc)
        return {"available": False, "reason": f"modeled AQI source unavailable: {exc}"}
    origin = now.floor("h")
    window = df[(df.timestamp > origin) & (df.timestamp <= origin + pd.Timedelta(hours=HORIZON_HOURS))].dropna(subset=["aqi"])
    if window.empty:
        return {"available": False, "reason": "modeled AQI has no values for the next 24 h"}
    recs = [{"forecast_time": r.timestamp.isoformat(), "aqi": float(r.aqi),
             "pm25": None if pd.isna(r.pm25) else float(r.pm25), "category": aqi_category(r.aqi)}
            for r in window.itertuples()]
    return {"available": True, "source": "Open-Meteo Air Quality API (CAMS model estimate)",
            "label": "modeled_estimate", "not_observed": True, "hours": len(recs), "values": recs}


def get_aqi_status(now=None, fetch_observed=None, fetch_modeled=None) -> dict:
    """Assemble the AQI status block. Fetchers are injectable for testing."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if fetch_observed is None:
        from src.ingestion.live_data import fetch_live_air_quality as fetch_observed
    if fetch_modeled is None:
        from src.aqi.open_meteo_air_quality import fetch_modeled_air_quality as fetch_modeled
    observed, frame = _observed_block(fetch_observed, now)
    readiness = assess_readiness(load_observed_aqi())
    return {
        "observed": observed,
        "modeled_forecast": _modeled_block(fetch_modeled, now),
        "ml_forecast": {"available": False, "reason": (
            "Supervised AQI model not trained: " + "; ".join(readiness["reasons_not_ready"])
            if not readiness["ready_for_supervised_training"] else
            "Archive is large enough to evaluate a model; none has been trained/validated yet.")},
        "readiness": readiness,
        "notes": ["Observed AQI is a sensor measurement; modeled AQI is a CAMS estimate and may differ.",
                  "No AQI value is ever forecast by the weather models or merged with weather by timestamp."],
    }
