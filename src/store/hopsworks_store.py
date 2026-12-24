"""Hopsworks Feature Store + Model Registry integration (optional).

STATUS: implemented against hopsworks 5.x client signatures that were
inspected locally, but NOT verified against a live Hopsworks project (no
credentials were available during development). Every public function
degrades to a structured "not available" result instead of raising when
credentials are missing, so local training/inference never depends on it.

Configure (see .env.example):  HOPSWORKS_API_KEY, HOPSWORKS_PROJECT (optional),
HOPSWORKS_HOST (optional, default app.hopsworks.ai).
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from src.config import MODEL_BUNDLE_PATH, PROCESSED_DIR, REPORTS_DIR, env

logger = logging.getLogger(__name__)
FEATURE_GROUP_WEATHER = "weather_features_lahore"
FEATURE_GROUP_AQI = "aqi_observations_lahore"
MODEL_NAME = "agentweather_lahore_forecast"


class HopsworksUnavailable(RuntimeError):
    """Credentials missing or the service cannot be reached."""


def is_configured() -> bool:
    return bool(env("HOPSWORKS_API_KEY"))


def _login():
    """Log in and return the Hopsworks project. Isolated for easy mocking."""
    if not is_configured():
        raise HopsworksUnavailable("HOPSWORKS_API_KEY is not set")
    try:
        import hopsworks
    except ImportError as exc:
        raise HopsworksUnavailable("hopsworks package is not installed (pip install hopsworks)") from exc
    kwargs = {"api_key_value": env("HOPSWORKS_API_KEY")}
    if env("HOPSWORKS_PROJECT"):
        kwargs["project"] = env("HOPSWORKS_PROJECT")
    if env("HOPSWORKS_HOST"):
        kwargs["host"] = env("HOPSWORKS_HOST")
    try:
        return hopsworks.login(**kwargs)
    except Exception as exc:  # noqa: BLE001 - network/auth errors vary by client version
        raise HopsworksUnavailable(f"Hopsworks login failed: {exc}") from exc


def status() -> dict:
    """Honest connection status: never reports 'connected' without a successful login."""
    if not is_configured():
        return {"configured": False, "connected": False,
                "message": "HOPSWORKS_API_KEY not set; using local files for features and models."}
    try:
        project = _login()
        return {"configured": True, "connected": True, "project": getattr(project, "name", None),
                "message": "Connected to Hopsworks."}
    except HopsworksUnavailable as exc:
        return {"configured": True, "connected": False, "message": str(exc)}


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out.columns = [c.lower() for c in out.columns]
    return out.drop_duplicates("timestamp")


def push_weather_features(df: pd.DataFrame | None = None, version: int = 1) -> dict:
    """Create/get the weather feature group and insert ``df`` (default: model_df.csv features)."""
    try:
        project = _login()
    except HopsworksUnavailable as exc:
        return {"ok": False, "message": str(exc)}
    if df is None:
        df = pd.read_csv(PROCESSED_DIR / "model_df.csv")
        features = pd.read_csv(PROCESSED_DIR / "feature_columns.csv")["feature"].tolist()
        df = df[["timestamp"] + features]
    df = _prepare_frame(df)
    fs = project.get_feature_store()
    fg = fs.get_or_create_feature_group(
        name=FEATURE_GROUP_WEATHER, version=version, primary_key=["timestamp"], event_time="timestamp",
        description="Hourly Lahore weather features (Open-Meteo derived), UTC.")
    fg.insert(df, write_options={"wait_for_job": False})
    return {"ok": True, "feature_group": FEATURE_GROUP_WEATHER, "version": version, "rows": len(df)}


def push_aqi_observations(df: pd.DataFrame, version: int = 1) -> dict:
    """Store OBSERVED AQI readings (never modeled estimates) in their own feature group."""
    try:
        project = _login()
    except HopsworksUnavailable as exc:
        return {"ok": False, "message": str(exc)}
    df = _prepare_frame(df)[["timestamp", "aqi", "pm25"]]
    fg = project.get_feature_store().get_or_create_feature_group(
        name=FEATURE_GROUP_AQI, version=version, primary_key=["timestamp"], event_time="timestamp",
        description="Observed AQI/PM2.5 for Lahore from PAQI/Hawanama sensors (observations only).")
    fg.insert(df, write_options={"wait_for_job": False})
    return {"ok": True, "feature_group": FEATURE_GROUP_AQI, "version": version, "rows": len(df)}


def read_weather_features(version: int = 1) -> pd.DataFrame | None:
    try:
        project = _login()
    except HopsworksUnavailable as exc:
        logger.warning("%s", exc)
        return None
    fg = project.get_feature_store().get_feature_group(FEATURE_GROUP_WEATHER, version=version)
    return fg.read()


def _numeric_metrics(bundle: dict) -> dict:
    """Flatten selected-model test metrics into {'<group>_<metric>': float}."""
    flat = {}
    for group, m in (bundle.get("test_metrics") or {}).items():
        for k, v in m.items():
            if isinstance(v, (int, float)) and v == v:
                flat[f"{group}_{k}"] = float(v)
    return flat


def register_model(bundle_path: Path = MODEL_BUNDLE_PATH) -> dict:
    """Upload the bundle + selection report to the Hopsworks Model Registry (new version)."""
    try:
        project = _login()
    except HopsworksUnavailable as exc:
        return {"ok": False, "message": str(exc)}
    import joblib
    bundle = joblib.load(bundle_path)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(bundle_path, Path(tmp) / bundle_path.name)
        for extra in ("weather_model_selection.json", "weather_model_test.csv"):
            if (REPORTS_DIR / extra).exists():
                shutil.copy(REPORTS_DIR / extra, Path(tmp) / extra)
        (Path(tmp) / "feature_columns.json").write_text(json.dumps(bundle["feature_columns"]))
        mr = project.get_model_registry()
        model = mr.sklearn.create_model(
            name=MODEL_NAME, metrics=_numeric_metrics(bundle),
            description="Lahore 24h weather forecast bundle (per-target selected baseline/Ridge/RF). "
                        f"Selected: {json.dumps(bundle['selected_models'])}",
            input_example=bundle["background"][bundle["feature_columns"]].head(1))
        model.save(tmp)
    return {"ok": True, "name": MODEL_NAME, "version": getattr(model, "version", None)}


def download_model(version: int | None = None, dest: Path | None = None) -> Path | None:
    """Download a registered bundle; returns the local bundle path or ``None``."""
    try:
        project = _login()
    except HopsworksUnavailable as exc:
        logger.warning("%s", exc)
        return None
    mr = project.get_model_registry()
    model = mr.get_model(MODEL_NAME, version=version)
    if model is None:
        return None
    folder = Path(model.download())
    found = list(folder.rglob(MODEL_BUNDLE_PATH.name))
    if not found:
        return None
    if dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(found[0], dest)
        return dest
    return found[0]


def load_bundle_with_fallback(version: int | None = None) -> tuple[dict, str]:
    """Registry bundle if configured and downloadable, otherwise the local file."""
    from src.forecasting.ml_forecast import load_bundle
    if is_configured():
        path = download_model(version)
        if path:
            return load_bundle(path), "hopsworks_registry"
        logger.warning("Registry model unavailable; falling back to local bundle")
    return load_bundle(), "local_file"


if __name__ == "__main__":
    import argparse
    from src.config import setup_logging
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["status", "push-features", "push-aqi", "register-model", "pull-model"])
    args = ap.parse_args()
    if args.action == "status":
        out = status()
    elif args.action == "push-features":
        out = push_weather_features()
    elif args.action == "push-aqi":
        from src.aqi.readiness import load_observed_aqi
        out = push_aqi_observations(load_observed_aqi())
    elif args.action == "register-model":
        out = register_model()
    else:
        out = {"path": str(download_model())}
    print(json.dumps(out, indent=2, default=str))
