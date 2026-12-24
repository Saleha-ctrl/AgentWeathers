"""Weather preprocessing: merge, feature engineering, targets, chronological split.

Design rules
------------
* Features at row ``t`` use only observations at times ``<= t`` (trailing
  rolling windows, positive lags). Targets are values at ``t + h``.
* Everything is computed on a regular hourly grid, so shifts/rolls are
  time-correct even if the source has gaps (incomplete rows are dropped).
* Splits are chronological with a 24 h purge between partitions so that no
  training target window overlaps validation/test targets.
* AQI is intentionally absent (see README: no overlapping AQI history).
* ``rain_probability`` and ``uv_index`` come from Open-Meteo's historical
  *forecast* API: they are provider model values, not observations.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src.config import HORIZONS, HORIZON_HOURS, PROCESSED_DIR, RAW_DIR, REPORTS_DIR, setup_logging
from src.utils.timeseries import continuity_report, normalize_timestamps, to_regular_hourly
from src.utils.wind import direction_to_sincos

logger = logging.getLogger(__name__)

SCALAR_VARS = ["temp", "precipitation", "rain_probability", "humidity", "uv_index", "wind_speed"]
DIRECTION_VARS = ["wind_direction_sin", "wind_direction_cos"]
TARGET_BASES = SCALAR_VARS + DIRECTION_VARS
REQUIRED_RAW = ["temp", "humidity", "precipitation", "wind_speed", "wind_direction",
                "rain_probability", "uv_index"]
TARGET_COLUMNS = [f"{v}_target" for v in TARGET_BASES]  # the 24 h targets (legacy names)
EXCLUDED_FROM_FEATURES = {"timestamp", "wind_direction"}


def target_col(base: str, horizon: int) -> str:
    """Column name of the target ``horizon`` hours ahead (24 h keeps the legacy name)."""
    return f"{base}_target" if horizon == HORIZON_HOURS else f"{base}_target_h{horizon:02d}"


def horizon_target_columns() -> list[str]:
    return [target_col(b, h) for b in TARGET_BASES for h in HORIZONS]


def create_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time, wind-vector, rolling, change and lag features (no leakage)."""
    df = normalize_timestamps(df)
    df = to_regular_hourly(df)
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    s, c = direction_to_sincos(df["wind_direction"])
    df["wind_direction_sin"], df["wind_direction_cos"] = s, c

    for col in ["temp", "humidity", "precipitation", "wind_speed"]:
        df[f"{col}_rolling_avg_3h"] = df[col].rolling(3).mean()
        df[f"{col}_rolling_avg_6h"] = df[col].rolling(6).mean()
        df[f"{col}_rolling_avg_24h"] = df[col].rolling(24).mean()
        df[f"{col}_rolling_std_24h"] = df[col].rolling(24).std()
        df[f"{col}_change"] = df[col].diff()

    for col in ["temp", "humidity", "wind_speed", "precipitation", "wind_direction_sin",
                "wind_direction_cos", "uv_index", "rain_probability"]:
        for lag in (1, 3, 24):
            df[f"{col}_lag_{lag}h"] = df[col].shift(lag)
    return df


def create_weather_targets(df: pd.DataFrame, horizons=None) -> pd.DataFrame:
    """Add targets: the 24 h-ahead ``*_target`` columns and, optionally, 1..24 h."""
    df = df.copy()
    horizons = [HORIZON_HOURS] if horizons is None else list(horizons)
    new = {target_col(b, h): df[b].shift(-h) for b in TARGET_BASES for h in horizons}
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


# Backward-compatible aliases (original names)
create_features = create_weather_features
create_targets = create_weather_targets


def load_merged_weather() -> pd.DataFrame:
    """Merge archive observations with forecast-derived rain probability / UV."""
    weather = normalize_timestamps(pd.read_csv(RAW_DIR / "historical_weather.csv"))
    fc = normalize_timestamps(pd.read_csv(RAW_DIR / "historical_forecast_features.csv"))
    weather = weather.drop(columns=["rain_probability", "uv_index"], errors="ignore")
    return weather.merge(fc[["timestamp", "rain_probability", "uv_index"]],
                         on="timestamp", how="left", validate="one_to_one")


def chronological_split(df: pd.DataFrame, gap_hours: int = HORIZON_HOURS,
                        train_frac: float = 0.70, val_frac: float = 0.15):
    """Time-ordered train/validation/test with ``gap_hours`` purge between sets.

    Boundaries are derived from row positions (identical to the original
    pipeline on contiguous data) but applied as timestamp masks so purging
    is in hours even if rows are missing.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    usable = len(df) - 2 * gap_hours
    if usable <= 0:
        raise ValueError("Not enough rows for chronological splitting.")
    n_train, n_val = int(usable * train_frac), int(usable * val_frac)
    ts = df["timestamp"]
    step = pd.Timedelta(hours=gap_hours + 1)
    train_last = ts.iloc[n_train - 1]
    val_first = train_last + step
    val_last = ts[ts >= val_first].iloc[n_val - 1]
    test_first = val_last + step
    train = df[ts <= train_last]
    val = df[(ts >= val_first) & (ts <= val_last)]
    test = df[ts >= test_first]
    for name, part in (("Train", train), ("Validation", val), ("Test", test)):
        if part.empty:
            raise ValueError(f"{name} split is empty.")
    return train.copy(), val.copy(), test.copy()


def assert_no_overlap(train, val, test, gap_hours: int = HORIZON_HOURS) -> None:
    """Fail if partitions are not strictly chronological with purged gaps."""
    gap = pd.Timedelta(hours=gap_hours)
    assert train.timestamp.max() + gap < val.timestamp.min(), "train/validation not purged"
    assert val.timestamp.max() + gap < test.timestamp.min(), "validation/test not purged"


def build_model_dataset(merged: pd.DataFrame):
    """Return (dataset, report) with features and all targets, NaN rows removed."""
    report: dict = {"input_rows": len(merged)}
    report["missing_before"] = {c: int(merged[c].isna().sum()) for c in REQUIRED_RAW}
    merged = merged.dropna(subset=REQUIRED_RAW)
    if len(merged) < 100:
        raise ValueError(f"Not enough complete weather records: {len(merged)}")
    report["continuity_of_complete_rows"] = continuity_report(merged["timestamp"])
    df = create_weather_targets(create_weather_features(merged), horizons=HORIZONS)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if df.empty:
        raise ValueError("Weather model dataset is empty.")
    return df, report


def main() -> None:
    setup_logging()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df, report = build_model_dataset(load_merged_weather())

    feature_columns = [c for c in df.columns
                       if c not in EXCLUDED_FROM_FEATURES and "_target" not in c]
    horizon_cols = horizon_target_columns()
    # Guard: no target column may leak into the feature list.
    assert not set(feature_columns) & set(horizon_cols)

    train, val, test = chronological_split(df)
    assert_no_overlap(train, val, test)

    for name, part in (("train", train), ("validation", val), ("test", test), ("model_df", df)):
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
    pd.Series(feature_columns).to_csv(PROCESSED_DIR / "feature_columns.csv", index=False, header=["feature"])
    pd.Series(TARGET_COLUMNS).to_csv(PROCESSED_DIR / "target_columns.csv", index=False, header=["target"])

    report.update({
        "dataset_shape": list(df.shape), "n_features": len(feature_columns),
        "n_24h_targets": len(TARGET_COLUMNS), "n_horizon_targets": len(horizon_cols),
        "splits": {n: {"rows": len(p), "start": p.timestamp.min().isoformat(),
                       "end": p.timestamp.max().isoformat()}
                   for n, p in (("train", train), ("validation", val), ("test", test))},
        "purge_gap_hours": HORIZON_HOURS,
    })
    (REPORTS_DIR / "preprocessing_report.json").write_text(json.dumps(report, indent=2, default=str))

    print("Weather preprocessing completed.")
    print("Full dataset:", df.shape)
    print("Training:", train.shape, "| Validation:", val.shape, "| Testing:", test.shape)
    print("Features:", len(feature_columns), "| 24h targets:", len(TARGET_COLUMNS),
          "| horizon targets:", len(horizon_cols))


if __name__ == "__main__":
    main()
