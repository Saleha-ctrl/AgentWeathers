import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_DIR
from src.features import preprocessing as pp
from tests.conftest import make_history


def test_weather_feature_creation_and_targets():
    df = make_history(60, end="2026-01-03T11:00:00Z", temp=20.0, humidity=50.0, wind_speed=3.0,
                      wind_direction=90.0, uv_index=1.0, rain_probability=0.0)
    out = pp.create_weather_targets(pp.create_weather_features(df))
    assert len(out) == 60
    assert "temp_lag_24h" in out and "temp_target" in out
    assert out["temp_target"].iloc[0] == 20.0
    assert pd.isna(out["temp_target"].iloc[-1])


def test_backward_compatible_aliases():
    assert pp.create_features is pp.create_weather_features
    assert pp.create_targets is pp.create_weather_targets


def test_features_use_only_past_values():
    """Changing a value at time t must not change features at earlier times."""
    base = make_history(80)
    changed = base.copy()
    changed.loc[60, ["temp", "humidity", "wind_speed"]] += 5
    a, b = pp.create_weather_features(base), pp.create_weather_features(changed)
    feature_cols = [c for c in a.columns if c != "timestamp"]
    pd.testing.assert_frame_equal(a.loc[:59, feature_cols], b.loc[:59, feature_cols])


def test_targets_are_future_values_with_correct_alignment():
    df = pp.create_weather_targets(pp.create_weather_features(make_history(100)), horizons=[1, 12, 24])
    assert np.allclose(df["temp_target_h01"].iloc[:-1], df["temp"].iloc[1:])
    assert np.allclose(df["temp_target_h12"].iloc[:-12], df["temp"].iloc[12:])
    assert np.allclose(df["temp_target"].iloc[:-24], df["temp"].iloc[24:])
    assert df["temp_target"].tail(24).isna().all()


def test_wind_direction_sin_cos_encoding():
    df = make_history(30, wind_direction=270.0)
    out = pp.create_weather_features(df)
    assert np.allclose(out["wind_direction_sin"], -1.0) and np.allclose(out["wind_direction_cos"], 0.0, atol=1e-12)
    out = pp.create_weather_features(make_history(30, wind_direction=0.0))
    assert np.allclose(out["wind_direction_cos"], 1.0)


def test_gap_in_data_does_not_misalign_lags():
    df = make_history(80)
    gappy = df.drop(index=range(40, 43)).reset_index(drop=True)
    out = pp.create_weather_features(gappy)
    assert len(out) == 80  # regular grid restored; missing hours are NaN rows
    assert out["temp"].isna().sum() == 3
    # row right after the gap must have a NaN 1h-lag only where the source hour is missing
    idx = out.index[out["timestamp"] == df.timestamp[43]][0]
    assert pd.isna(out.loc[idx, "temp_lag_3h"]) and not pd.isna(out.loc[idx, "temp_lag_24h"])


def test_duplicate_timestamps_are_removed():
    df = make_history(40)
    dup = pd.concat([df, df.iloc[[10]]], ignore_index=True)
    assert len(pp.create_weather_features(dup)) == 40


def test_chronological_split_is_ordered_and_purged():
    df, _ = pp.build_model_dataset(pp.load_merged_weather())
    train, val, test = pp.chronological_split(df)
    pp.assert_no_overlap(train, val, test)
    assert train.timestamp.is_monotonic_increasing
    assert train.timestamp.max() < val.timestamp.min() < val.timestamp.max() < test.timestamp.min()
    assert (len(train), len(val), len(test)) == (2973, 637, 638)  # unchanged from the original pipeline


def test_no_random_split_signature():
    """Every validation/test timestamp is later than every training timestamp."""
    tr, va, te = (pd.read_csv(PROCESSED_DIR / f"{n}.csv", usecols=["timestamp"]) for n in ("train", "validation", "test"))
    assert tr.timestamp.max() < va.timestamp.min() and va.timestamp.max() < te.timestamp.min()


def test_feature_target_separation():
    feats = pd.read_csv(PROCESSED_DIR / "feature_columns.csv")["feature"].tolist()
    assert len(feats) == 56
    assert not [c for c in feats if "_target" in c]
    assert "timestamp" not in feats and "wind_direction" not in feats
    targets = pd.read_csv(PROCESSED_DIR / "target_columns.csv")["target"].tolist()
    assert len(targets) == 8 and set(targets) <= set(pd.read_csv(PROCESSED_DIR / "train.csv", nrows=1).columns)


def test_processed_data_has_no_missing_values():
    df = pd.read_csv(PROCESSED_DIR / "model_df.csv")
    assert not df.isna().any().any()


def test_too_little_data_raises():
    with pytest.raises(ValueError):
        pp.build_model_dataset(make_history(50))
