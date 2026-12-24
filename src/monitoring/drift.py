"""Input-drift monitoring against the *training* reference distribution.

What this does: compares recent observed inputs with the distribution the
models were trained on (stored in the model bundle), using the Population
Stability Index (PSI) on quintile bins plus the share of values outside the
training range.

What this does NOT do: detect model degradation. That needs realised
forecast errors (see ``performance.py``) and is reported as
"insufficient_reference_data" until enough forecasts have matured.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import DRIFT_LOG_PATH
from src.utils.wind import direction_to_sincos

logger = logging.getLogger(__name__)
PSI_MODERATE, PSI_DRIFT = 0.10, 0.25
MIN_CURRENT_SAMPLES = 24
EPS = 1e-4


def population_stability_index(reference, current, bins: int = 10) -> float:
    """PSI between two samples using reference-quantile bins (legacy helper)."""
    ref = pd.Series(reference).dropna().astype(float)
    cur = pd.Series(current).dropna().astype(float)
    if len(ref) < 20 or len(cur) < 20:
        raise ValueError("At least 20 non-null observations are required in each sample.")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0] / len(ref)
    c = np.histogram(cur, bins=edges)[0] / len(cur)
    return float(np.sum((c - r) * np.log((c + EPS) / (r + EPS))))


def psi_vs_deciles(current, deciles) -> float | None:
    """PSI of ``current`` against stored reference deciles, merged into quintiles.

    Quintiles (5 bins) keep small-sample noise manageable. Returns ``None``
    when the reference is degenerate (e.g. precipitation is mostly zero).
    """
    cur = pd.Series(current).dropna().astype(float).to_numpy()
    edges = np.asarray(deciles, float)[::2]  # 0,20,40,60,80,100 %
    edges = np.unique(edges)
    if len(edges) < 4 or len(cur) < MIN_CURRENT_SAMPLES:
        return None
    inner = edges[1:-1]
    counts = np.bincount(np.digitize(cur, inner, right=True), minlength=len(edges) - 1) / len(cur)
    # Reference mass per bin is ~ equal-by-construction except where ties merged edges.
    ref_p = np.full(len(edges) - 1, 1.0 / (len(edges) - 1))
    return float(np.sum((counts - ref_p) * np.log((counts + EPS) / (ref_p + EPS))))


def classify(psi: float | None) -> str:
    if psi is None:
        return "not_assessable"
    return "drift" if psi >= PSI_DRIFT else "moderate" if psi >= PSI_MODERATE else "stable"


def check_input_drift(history: pd.DataFrame, bundle: dict, window_hours: int = 48) -> dict:
    """Compare the last ``window_hours`` of observations with the training reference."""
    ref = (bundle or {}).get("reference_stats")
    if not ref:
        return {"status": "no_reference", "features": [], "message": "Model bundle has no reference statistics."}
    df = history.sort_values("timestamp").tail(window_hours).copy()
    if len(df) < MIN_CURRENT_SAMPLES:
        return {"status": "insufficient_data", "features": [],
                "message": f"Need >= {MIN_CURRENT_SAMPLES} recent observations, have {len(df)}."}
    df["wind_direction_sin"], df["wind_direction_cos"] = direction_to_sincos(df["wind_direction"])
    rows = []
    for var, stats in ref.items():
        if var not in df:
            continue
        psi = psi_vs_deciles(df[var], stats["deciles"])
        vals = df[var].dropna()
        out_frac = float(((vals < stats["min"]) | (vals > stats["max"])).mean()) if len(vals) else 0.0
        rows.append({"feature": var, "psi": None if psi is None else round(psi, 3),
                     "status": classify(psi), "outside_training_range_frac": round(out_frac, 3),
                     "recent_mean": round(float(vals.mean()), 3), "training_mean": round(stats["mean"], 3)})
    flagged = [r["feature"] for r in rows if r["status"] == "drift" or r["outside_training_range_frac"] > 0.2]
    status = "drift" if flagged else ("moderate" if any(r["status"] == "moderate" for r in rows) else "stable")
    return {"status": status, "window_hours": window_hours, "features": rows, "flagged": flagged,
            "message": (f"Inputs differ from the training distribution for: {', '.join(flagged)}. "
                        "ML forecasts may be less reliable."
                        if flagged else "Recent inputs resemble the training distribution."),
            "caveat": "PSI on ~48 hourly samples is indicative only; models were trained on May-Nov data."}


def log_drift_event(report: dict, path=DRIFT_LOG_PATH) -> None:
    """Append a drift report to the JSONL event log (only non-stable statuses by default)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": datetime.now(timezone.utc).isoformat(), "status": report.get("status"),
             "flagged": report.get("flagged", []), "message": report.get("message")}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")


def compare_data(reference_df, current_df, columns) -> pd.DataFrame:
    """Legacy helper: PSI table for two frames."""
    rows = []
    for col in columns:
        if col in reference_df and col in current_df:
            try:
                psi = population_stability_index(reference_df[col], current_df[col])
                rows.append({"feature": col, "psi": psi, "status": "drift" if psi >= 0.2 else "stable"})
            except ValueError as exc:
                rows.append({"feature": col, "psi": None, "status": str(exc)})
    return pd.DataFrame(rows)
