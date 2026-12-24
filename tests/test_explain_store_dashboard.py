import os

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.explain import explainer as xai
from src.store import hopsworks_store as hw
from src.training import forecast_models as fm


def learned_group(bundle):
    for g, n in bundle["selected_models"].items():
        if n in fm.LEARNED:
            return g
    pytest.skip("no learned models selected")


def baseline_group(bundle):
    for g, n in bundle["selected_models"].items():
        if n in fm.BASELINES:
            return g
    pytest.skip("no baseline groups selected")


def test_shap_explains_the_actual_model_additively(bundle):
    g = learned_group(bundle)
    ex = xai.explain_shap(bundle, g, bundle["background"].head(15), horizon=12)
    assert ex["supported"] and ex["model"] == bundle["selected_models"][g]
    assert ex["additivity_max_error"] < 1e-6  # base + sum(SHAP) reproduces the model's own prediction
    assert ex["values"].shape == (15, len(bundle["feature_columns"]))


def test_every_learned_group_is_explainable(bundle):
    for g, n in bundle["selected_models"].items():
        if n in fm.LEARNED:
            imp = xai.global_importance(bundle, g, 24)
            assert len(imp) == 56 and (imp.mean_abs_shap >= 0).all() and imp.mean_abs_shap.sum() > 0


def test_baselines_are_reported_as_unsupported_not_faked(bundle):
    ex = xai.explain_shap(bundle, baseline_group(bundle), bundle["background"].head(2))
    assert ex["supported"] is False and "no learned parameters" in ex["reason"]
    assert xai.top_features(ex).empty


def test_lime_runs_for_learned_model(bundle):
    g = learned_group(bundle)
    out = xai.explain_lime(bundle, g, bundle["background"].head(1), horizon=6, num_features=5)
    assert out["supported"] and len(out["weights"]) == 5


def test_invalid_horizon_rejected():
    with pytest.raises(ValueError):
        xai.output_index("temp", 25)
    assert xai.output_index("wind_direction", 3, "cos") == 26


# ---------------------------------------------------------------- Hopsworks
def test_hopsworks_not_configured_degrades_gracefully(monkeypatch):
    monkeypatch.delenv("HOPSWORKS_API_KEY", raising=False)
    s = hw.status()
    assert s == {"configured": False, "connected": False, "message": s["message"]}
    assert hw.register_model()["ok"] is False and hw.push_weather_features()["ok"] is False
    assert hw.read_weather_features() is None and hw.download_model() is None


def test_load_bundle_falls_back_to_local_file(monkeypatch):
    monkeypatch.delenv("HOPSWORKS_API_KEY", raising=False)
    b, origin = hw.load_bundle_with_fallback()
    assert origin == "local_file" and "feature_columns" in b


class FakeFG:
    def __init__(self): self.inserted = None
    def insert(self, df, **kw): self.inserted = df


class FakeFS:
    def __init__(self): self.fg, self.kwargs = FakeFG(), None
    def get_or_create_feature_group(self, **kw): self.kwargs = kw; return self.fg


class FakeModel:
    version = 3
    def save(self, path): self.saved = path


class FakeProject:
    name = "fake"
    def __init__(self): self.fs, self.model = FakeFS(), FakeModel()
    def get_feature_store(self): return self.fs
    def get_model_registry(self):
        proj = self
        return type("MR", (), {"sklearn": type("S", (), {"create_model": lambda s, **kw: proj.model})()})()


def test_hopsworks_calls_with_mocked_client(monkeypatch, bundle):
    """Verifies our call structure only; this does NOT prove a live Hopsworks connection."""
    fake = FakeProject()
    monkeypatch.setenv("HOPSWORKS_API_KEY", "dummy")
    monkeypatch.setattr(hw, "_login", lambda: fake)
    assert hw.status()["connected"] is True
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC"), "Temp": [1, 2, 3]})
    r = hw.push_weather_features(df)
    assert r["ok"] and fake.fs.kwargs["primary_key"] == ["timestamp"] and "temp" in fake.fs.fg.inserted.columns
    assert hw.register_model()["version"] == 3 and hasattr(fake.model, "saved")


def test_hopsworks_login_failure_reported_honestly(monkeypatch):
    monkeypatch.setenv("HOPSWORKS_API_KEY", "dummy")
    monkeypatch.setattr(hw, "_login", lambda: (_ for _ in ()).throw(hw.HopsworksUnavailable("bad key")))
    s = hw.status()
    assert s["configured"] and not s["connected"] and "bad key" in s["message"]


def test_numeric_metrics_flattening(bundle):
    m = hw._numeric_metrics(bundle)
    assert m and all(isinstance(v, float) for v in m.values())


# ---------------------------------------------------------------- dashboard
def test_dashboard_renders_from_backend_in_replay_mode(monkeypatch):
    monkeypatch.setenv("AGENTWEATHER_SOURCE", "replay")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 7
    assert any("REPLAY" in w.value for w in at.warning)  # old data is never presented as current
    labels = {m.label for m in at.metric}
    assert {"Temperature", "Humidity", "AQI"} <= labels
