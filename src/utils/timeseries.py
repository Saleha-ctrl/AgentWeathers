"""Timestamp normalisation and continuity helpers."""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)
HOUR = pd.Timedelta(hours=1)


def normalize_timestamps(df: pd.DataFrame, column: str = "timestamp") -> pd.DataFrame:
    """Return a copy with ``column`` parsed as tz-aware UTC, sorted, de-duplicated.

    Naive timestamps are assumed to already be UTC (all project APIs are
    requested with ``timezone=UTC``). Unparseable rows are dropped.
    """
    out = df.copy()
    out[column] = pd.to_datetime(out[column], utc=True, errors="coerce")
    bad = int(out[column].isna().sum())
    if bad:
        logger.warning("Dropping %d rows with unparseable timestamps", bad)
        out = out.dropna(subset=[column])
    n_before = len(out)
    out = out.sort_values(column).drop_duplicates(subset=column, keep="last")
    if len(out) != n_before:
        logger.warning("Dropped %d duplicate timestamps", n_before - len(out))
    return out.reset_index(drop=True)


def continuity_report(timestamps: pd.Series, freq: pd.Timedelta = HOUR) -> dict:
    """Describe gaps in an hourly timestamp series."""
    ts = pd.to_datetime(timestamps, utc=True).sort_values().reset_index(drop=True)
    if ts.empty:
        return {"rows": 0, "start": None, "end": None, "missing_hours": 0,
                "gaps": [], "is_continuous": False}
    diffs = ts.diff().dropna()
    gap_idx = diffs[diffs != freq].index
    gaps = [{"after": ts[i - 1].isoformat(), "before": ts[i].isoformat(),
             "missing_hours": int(diffs[i] / freq) - 1} for i in gap_idx]
    return {"rows": int(len(ts)), "start": ts.iloc[0].isoformat(),
            "end": ts.iloc[-1].isoformat(),
            "missing_hours": int(sum(g["missing_hours"] for g in gaps)),
            "gaps": gaps, "is_continuous": not gaps}


def to_regular_hourly(df: pd.DataFrame, column: str = "timestamp") -> pd.DataFrame:
    """Reindex to a complete hourly grid (missing hours become NaN rows).

    This makes ``shift``/``rolling`` operations time-correct even when the
    source data has gaps.
    """
    if df.empty:
        return df.copy()
    idx = pd.date_range(df[column].min(), df[column].max(), freq="h", tz="UTC")
    out = df.set_index(column).reindex(idx)
    out.index.name = column
    return out.reset_index()


def hours_since(ts: pd.Timestamp, now: pd.Timestamp | None = None) -> float:
    """Age of ``ts`` in hours relative to ``now`` (UTC)."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    return float((now - pd.Timestamp(ts)) / HOUR)
