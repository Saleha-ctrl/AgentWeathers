"""AQI categories (US-EPA style bands used by the PAQI feed)."""
from __future__ import annotations

BANDS = [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for Sensitive Groups"),
         (200, "Unhealthy"), (300, "Very Unhealthy"), (float("inf"), "Hazardous")]


def aqi_category(value) -> str:
    """Category label for an AQI value ("Unknown" if missing)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "Unknown"
    if v != v or v < 0:
        return "Unknown"
    for upper, label in BANDS:
        if v <= upper:
            return label
    return "Unknown"
