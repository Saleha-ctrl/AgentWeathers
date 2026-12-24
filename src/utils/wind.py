"""Circular helpers for wind direction (meteorological degrees, 0-360)."""
from __future__ import annotations

import numpy as np


def direction_to_sincos(degrees):
    """Convert degrees to (sin, cos) components."""
    rad = np.deg2rad(np.asarray(degrees, dtype=float))
    return np.sin(rad), np.cos(rad)


def sincos_to_direction(sin_component, cos_component):
    """Convert (sin, cos) components to degrees in [0, 360).

    ``arctan2(sin, cos)`` is the correct inverse of ``(sin(theta), cos(theta))``.
    """
    angle = np.degrees(np.arctan2(np.asarray(sin_component, dtype=float),
                                  np.asarray(cos_component, dtype=float)))
    return (angle + 360.0) % 360.0


def circular_error(pred_deg, true_deg):
    """Absolute smallest angular difference in degrees, range [0, 180]."""
    pred = np.asarray(pred_deg, dtype=float)
    true = np.asarray(true_deg, dtype=float)
    return np.abs((pred - true + 180.0) % 360.0 - 180.0)


def degrees_to_compass(degrees: float) -> str:
    """16-point compass label for a direction in degrees."""
    points = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return points[int(((float(degrees) % 360) + 11.25) // 22.5) % 16]
