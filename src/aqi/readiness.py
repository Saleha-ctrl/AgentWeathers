"""Decide whether the archived AQI observations can support supervised learning.

The thresholds are deliberately conservative heuristics, not statistical
guarantees: a 24 h-ahead AQI model needs several weeks of hourly data that
span varied conditions, and AQI in Lahore is strongly seasonal.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from src.config import AQI_ARCHIVE_PATH, RAW_DIR, REPORTS_DIR
from src.utils.timeseries import continuity_report, normalize_timestamps

logger = logging.getLogger(__name__)
MIN_OBSERVATIONS = 24 * 60     # 60 days of hourly data
MIN_SPAN_DAYS = 60
MIN_COVERAGE = 0.90


def load_observed_aqi() -> pd.DataFrame:
    """Union of the persistent archive and the raw PAQI snapshot (de-duplicated)."""
    frames = [pd.read_csv(p) for p in (AQI_ARCHIVE_PATH, RAW_DIR / "paqi_lahore_historical.csv") if p.exists()]
    if not frames:
        return pd.DataFrame(columns=["timestamp", "pm25", "aqi"])
    return normalize_timestamps(pd.concat(frames, ignore_index=True))


def assess_readiness(df: pd.DataFrame) -> dict:
    """Return a JSON-serialisable readiness assessment."""
    df = df.dropna(subset=["aqi"]) if len(df) else df
    n = len(df)
    cont = continuity_report(df["timestamp"]) if n else continuity_report(pd.Series([], dtype="datetime64[ns, UTC]"))
    span_h = ((df.timestamp.max() - df.timestamp.min()).total_seconds() / 3600 + 1) if n else 0
    coverage = n / span_h if span_h else 0.0
    reasons = []
    if n < MIN_OBSERVATIONS:
        reasons.append(f"only {n} observations (< {MIN_OBSERVATIONS} required)")
    if span_h / 24 < MIN_SPAN_DAYS:
        reasons.append(f"history spans {span_h / 24:.1f} days (< {MIN_SPAN_DAYS} required)")
    if coverage < MIN_COVERAGE:
        reasons.append(f"hourly coverage {coverage:.0%} (< {MIN_COVERAGE:.0%} required)")
    result = {"observations": n, "span_days": round(span_h / 24, 2), "hourly_coverage": round(coverage, 3),
              "start": cont["start"], "end": cont["end"], "gaps": cont["gaps"][:10],
              "ready_for_supervised_training": not reasons, "reasons_not_ready": reasons,
              "thresholds": {"min_observations": MIN_OBSERVATIONS, "min_span_days": MIN_SPAN_DAYS,
                             "min_coverage": MIN_COVERAGE}}
    if n:
        result["descriptive_stats"] = {k: round(float(v), 1) for k, v in
                                       df["aqi"].describe()[["min", "mean", "max"]].items()}
    return result


def write_readiness_report() -> dict:
    result = assess_readiness(load_observed_aqi())
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "aqi_readiness.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(write_readiness_report(), indent=2))
