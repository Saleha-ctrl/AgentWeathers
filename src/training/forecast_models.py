"""Shared definition of forecast targets, baselines, learned models and post-processing.

Used identically by training/evaluation and by live inference so that the two
can never diverge.

Output layout per group (``H`` = 24 horizons):
  * scalar groups  -> ``(n, 24)``  value at origin+1h ... origin+24h
  * wind_direction -> ``(n, 48)``  sin(h1..h24) followed by cos(h1..h24)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import HORIZONS, HORIZON_HOURS
from src.features.preprocessing import DIRECTION_VARS, SCALAR_VARS, target_col
from src.utils.wind import direction_to_sincos

GROUPS = SCALAR_VARS + ["wind_direction"]
BASELINES = ["persistence", "seasonal_naive_24h", "hourly_climatology"]
LEARNED = ["ridge", "random_forest"]
RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0]
# Models must beat the best baseline by this relative margin to be selected.
SELECTION_MARGIN = 0.02
# MAE rewards predicting 0 for zero-inflated precipitation, so RMSE is used there.
SELECTION_METRIC = {"precipitation": "rmse", "wind_direction": "circular_mae"}
DEFAULT_SELECTION_METRIC = "mae"


def selection_metric(group: str) -> str:
    return SELECTION_METRIC.get(group, DEFAULT_SELECTION_METRIC)


def group_bases(group: str) -> list[str]:
    return DIRECTION_VARS if group == "wind_direction" else [group]


def group_target_columns(group: str) -> list[str]:
    """Ordered target columns for a group (sin block then cos block for wind)."""
    return [target_col(b, h) for b in group_bases(group) for h in HORIZONS]


def with_wind_components(series: pd.DataFrame) -> pd.DataFrame:
    """Add wind_direction_sin/cos columns to a raw series."""
    out = series.copy()
    s, c = direction_to_sincos(out["wind_direction"])
    out["wind_direction_sin"], out["wind_direction_cos"] = s, c
    return out


def index_by_time(series: pd.DataFrame) -> pd.DataFrame:
    return with_wind_components(series).set_index("timestamp").sort_index()


# ------------------------------------------------------------------ baselines
def compute_climatology(series_idx: pd.DataFrame) -> dict[str, list[float]]:
    """Mean by hour-of-day for every base variable (from the given history only)."""
    bases = SCALAR_VARS + DIRECTION_VARS
    by_hour = series_idx[bases].groupby(series_idx.index.hour).mean()
    return {b: by_hour[b].reindex(range(24)).tolist() for b in bases}


def baseline_predict(kind: str, group: str, origins: pd.DatetimeIndex,
                     series_idx: pd.DataFrame, climatology: dict) -> np.ndarray:
    """Baseline forecasts for each origin, using only data at times <= origin."""
    blocks = []
    for base in group_bases(group):
        if kind == "persistence":
            now = series_idx[base].reindex(origins).to_numpy()
            blocks.append(np.repeat(now[:, None], HORIZON_HOURS, axis=1))
        elif kind == "seasonal_naive_24h":  # same hour of the previous day
            cols = [series_idx[base].reindex(origins + pd.Timedelta(hours=h - 24)).to_numpy()
                    for h in HORIZONS]
            blocks.append(np.column_stack(cols))
        elif kind == "hourly_climatology":
            table = np.asarray(climatology[base])
            cols = [table[((origins + pd.Timedelta(hours=h)).hour).to_numpy()] for h in HORIZONS]
            blocks.append(np.column_stack(cols))
        else:
            raise ValueError(f"Unknown baseline: {kind}")
    return np.hstack(blocks)


# ------------------------------------------------------------ learned models
def make_estimator(name: str, alpha: float = 10.0):
    if name == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=8, max_features=0.5,
                                     random_state=42, n_jobs=-1)
    raise ValueError(f"Unknown learned model: {name}")


def postprocess(group: str, pred: np.ndarray) -> np.ndarray:
    """Enforce physical bounds. Direction components are limited to [-1, 1]."""
    pred = np.asarray(pred, dtype=float)
    if group == "wind_direction":
        return np.clip(pred, -1.0, 1.0)
    lo, hi = {"rain_probability": (0, 100), "humidity": (0, 100)}.get(group, (0, None))
    return np.clip(pred, lo, hi)
