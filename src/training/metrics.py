"""Evaluation metrics, including circular wind-direction metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.wind import circular_error, sincos_to_direction


def regression_metrics(y_true, y_pred) -> dict:
    """MAE / RMSE / R2 over all values (rows x horizons flattened).

    R2 is ``nan`` if the target is (near) constant, where it is undefined.
    """
    yt, yp = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-12 else float("nan")
    return {"mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))), "r2": r2}


def direction_metrics(y_true_sc, y_pred_sc) -> dict:
    """Circular metrics from stacked [sin_h1..sin_hH, cos_h1..cos_hH] arrays."""
    yt, yp = np.asarray(y_true_sc, float), np.asarray(y_pred_sc, float)
    half = yt.shape[1] // 2
    err = circular_error(sincos_to_direction(yp[:, :half], yp[:, half:]),
                         sincos_to_direction(yt[:, :half], yt[:, half:]))
    return {"circular_mae": float(err.mean()),
            "circular_rmse": float(np.sqrt(np.mean(err ** 2)))}


def per_horizon_mae(y_true, y_pred) -> np.ndarray:
    return np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float)).mean(axis=0)


def per_horizon_circular_mae(y_true_sc, y_pred_sc) -> np.ndarray:
    yt, yp = np.asarray(y_true_sc, float), np.asarray(y_pred_sc, float)
    half = yt.shape[1] // 2
    return circular_error(sincos_to_direction(yp[:, :half], yp[:, half:]),
                          sincos_to_direction(yt[:, :half], yt[:, half:])).mean(axis=0)


def brier_score(prob01, outcome01) -> float:
    return float(np.mean((np.asarray(prob01, float) - np.asarray(outcome01, float)) ** 2))
