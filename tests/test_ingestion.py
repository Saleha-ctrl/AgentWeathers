import numpy as np
import pandas as pd
import pytest
import requests

from src.ingestion import http, live_data, paqi
from src.ingestion.http import IngestionError, get_json
from src.ingestion.live_weather import process_live_weather
from src.ingestion.validation import (DataValidationError, check_freshness, clean_weather_frame, fill_short_gaps,
                                      open_meteo_payload_to_frame, validate_aqi_frame)
from tests.conftest import make_history


def payload(n=6, **over):
    times = [f"2026-12-13T{h:02d}:00" for h in range(n)]
    hourly = {"time": times, "temperature_2m": [10.0 + h for h in range(n)], "relative_humidity_2m": [80] * n,
              "precipitation": [0.0] * n, "precipitation_probability": [5] * n, "uv_index": [0.0] * n,
              "wind_speed_10m": [4.0] * n, "wind_direction_10m": [350.0] * n}
    hourly.update(over)
    return {"hourly": hourly}


def test_payload_to_frame_normalises_timestamps_to_utc():
    df = open_meteo_payload_to_frame(payload())
    assert str(df.timestamp.dt.tz) == "UTC" and df.timestamp.is_monotonic_increasing
    assert {"temp", "humidity", "wind_direction"} <= set(df.columns)


@pytest.mark.parametrize("bad", [{}, {"hourly": {}}, {"hourly": {"time": []}}, None])
def test_payload_without_hourly_data_is_rejected(bad):
    with pytest.raises(DataValidationError):
        open_meteo_payload_to_frame(bad)


def test_payload_length_mismatch_rejected():
    with pytest.raises(DataValidationError):
        open_meteo_payload_to_frame(payload(temperature_2m=[1.0, 2.0]))


def test_payload_with_null_values_keeps_nan_not_zero():
    df = open_meteo_payload_to_frame(payload(temperature_2m=[1, None, 3, 4, 5, 6]))
    assert df["temp"].isna().sum() == 1


def test_missing_optional_field_in_live_payload_is_tolerated():
    p = payload(); del p["hourly"]["uv_index"]
    df = process_live_weather(p)
    assert "uv_index" not in df.columns and len(df) == 6


def test_out_of_range_values_become_nan_not_clipped():
    df = open_meteo_payload_to_frame(payload(temperature_2m=[10, 99, 10, 10, 10, 10], relative_humidity_2m=[80, 80, 140, 80, 80, 80]))
    clean, rep = clean_weather_frame(df)
    assert clean["temp"].isna().sum() == 1 and clean["humidity"].isna().sum() == 1
    assert rep["out_of_range"] == {"temp": 1, "humidity": 1}


def test_wind_direction_360_wraps_to_zero():
    df = open_meteo_payload_to_frame(payload(wind_direction_10m=[360.0] * 6))
    clean, _ = clean_weather_frame(df)
    assert (clean["wind_direction"] == 0).all()


def test_short_gaps_are_interpolated_but_precipitation_is_not():
    df = make_history(30, precipitation=1.0)
    df.loc[10:11, ["temp", "precipitation", "wind_direction"]] = np.nan
    out = fill_short_gaps(df)
    assert out.loc[10:11, "temp"].notna().all() and out.loc[10:11, "precipitation"].isna().all()
    assert out.loc[10:11, "wind_direction"].between(0, 360).all()


def test_long_gaps_are_not_filled():
    df = make_history(30); df.loc[5:12, "temp"] = np.nan
    assert fill_short_gaps(df, limit=3)["temp"].isna().sum() >= 5


def test_wind_direction_interpolates_across_north():
    df = make_history(10, wind_direction=0.0)
    df.loc[3, "wind_direction"] = 350.0; df.loc[5, "wind_direction"] = 10.0; df.loc[4, "wind_direction"] = np.nan
    v = fill_short_gaps(df).loc[4, "wind_direction"]
    assert min(v, 360 - v) < 1.0  # ~0 degrees, not the naive mean of 350 and 10 (=180)


def test_freshness_check():
    now = pd.Timestamp("2026-12-13T12:00:00Z")
    assert check_freshness(pd.Timestamp("2026-12-13T11:00:00Z"), 3, now)["is_fresh"]
    assert not check_freshness(pd.Timestamp("2026-12-13T05:00:00Z"), 3, now)["is_fresh"]
    assert not check_freshness(None, 3, now)["is_fresh"]


class FakeResp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body if body is not None else {"ok": True}
    def json(self): return self._body
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class FakeSession:
    def __init__(self, items): self.items, self.calls = list(items), 0
    def get(self, url, params=None, timeout=None):
        self.calls += 1
        item = self.items.pop(0)
        if isinstance(item, Exception): raise item
        return item


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: None)


def test_get_json_retries_transient_errors_then_succeeds():
    s = FakeSession([requests.ConnectionError("down"), FakeResp(503), FakeResp(200, {"a": 1})])
    assert get_json("http://x", session=s) == {"a": 1} and s.calls == 3


def test_get_json_gives_up_after_retries():
    s = FakeSession([requests.Timeout("t")] * 3)
    with pytest.raises(IngestionError):
        get_json("http://x", session=s)
    assert s.calls == 3


def test_get_json_does_not_retry_client_errors():
    s = FakeSession([FakeResp(404), FakeResp(200)])
    with pytest.raises(IngestionError):
        get_json("http://x", session=s)
    assert s.calls == 1


def test_get_json_rejects_non_json():
    class Bad(FakeResp):
        def json(self): raise ValueError("no json")
    with pytest.raises(IngestionError):
        get_json("http://x", session=FakeSession([Bad()]))


def test_paqi_processing_dedupes_and_sorts():
    data = {"readings": [{"timestamp": "2026-12-11T16:00:00Z", "avg_pm25": 60, "avg_aqi": 150},
                         {"timestamp": "2026-12-11T15:00:00Z", "avg_pm25": 50, "avg_aqi": 140},
                         {"timestamp": "2026-12-11T16:00:00Z", "avg_pm25": 61, "avg_aqi": 151}]}
    df = paqi.process_air_quality(data)
    assert len(df) == 2 and df.timestamp.is_monotonic_increasing and df.iloc[-1]["aqi"] == 151


@pytest.mark.parametrize("data", [{}, {"readings": []}, None])
def test_paqi_empty_response_raises(data):
    with pytest.raises(DataValidationError):
        paqi.process_air_quality(data)


def test_invalid_aqi_values_nulled_and_all_invalid_rejected():
    ok = validate_aqi_frame(pd.DataFrame({"aqi": [100, -5, 5000], "pm25": [10, 10, 10]}))
    assert ok["aqi"].notna().sum() == 1
    with pytest.raises(DataValidationError):
        validate_aqi_frame(pd.DataFrame({"aqi": [-1, 9999]}))


def test_aqi_failure_never_blocks_weather(monkeypatch):
    def boom(*a, **k): raise IngestionError("aqi provider down")
    monkeypatch.setattr(live_data, "fetch_historical_data", boom)
    assert live_data.fetch_live_air_quality() is None


def test_aqi_archive_deduplicates(tmp_path):
    f = pd.DataFrame({"timestamp": pd.to_datetime(["2026-12-11T15:00Z", "2026-12-11T16:00Z"]), "aqi": [1, 2], "pm25": [1, 2]})
    path = tmp_path / "a.csv"
    paqi.archive_observations(f, path); out = paqi.archive_observations(f, path)
    assert len(out) == 2
