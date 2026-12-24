"""Fair comparison of baselines and learned models for 1-24 h weather forecasts.

Protocol
--------
1. Fit learned models on TRAIN, evaluate every candidate on VALIDATION.
2. Select per target group using validation only. A learned model must beat
   the best baseline by ``SELECTION_MARGIN`` (2 %) to be chosen.
3. Refit learned models on TRAIN+VALIDATION and score every candidate on the
   untouched TEST set (reporting only; it never influences selection).
4. Save the bundle (models + metadata + drift reference) and reports.

Run:  python -m src.training.model_comparison
"""
from __future__ import annotations

import json
import logging
import platform
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import HORIZONS, MODEL_BUNDLE_PATH, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, setup_logging
from src.features.preprocessing import load_merged_weather
from src.training import forecast_models as fm
from src.training.metrics import (direction_metrics, per_horizon_circular_mae, per_horizon_mae,
                                  regression_metrics)

logger = logging.getLogger(__name__)
SCHEMA_VERSION = 2
DRIFT_VARS = ["temp", "humidity", "precipitation", "wind_speed", "rain_probability",
              "uv_index", "wind_direction_sin", "wind_direction_cos"]


def load_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run: python -m src.features.preprocessing")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path.name} is empty")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def score(group: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return direction_metrics(y_true, y_pred) if group == "wind_direction" else regression_metrics(y_true, y_pred)


def horizon_errors(group: str, y_true, y_pred) -> np.ndarray:
    return per_horizon_circular_mae(y_true, y_pred) if group == "wind_direction" else per_horizon_mae(y_true, y_pred)


def evaluate_candidates(group, fit_df, eval_df, features, series_idx, clim, alpha_fixed=None):
    """Fit learned models on ``fit_df``; return predictions of all candidates on ``eval_df``."""
    cols = fm.group_target_columns(group)
    Xf, Yf, Xe = fit_df[features], fit_df[cols].to_numpy(), eval_df[features]
    origins = pd.DatetimeIndex(eval_df["timestamp"])
    preds, fitted, info = {}, {}, {}
    for kind in fm.BASELINES:
        preds[kind] = fm.baseline_predict(kind, group, origins, series_idx, clim)
        if np.isnan(preds[kind]).any():
            raise ValueError(f"{kind} baseline produced NaN for {group}")
    # Ridge: alpha chosen by the (validation) score when not fixed.
    y_eval = eval_df[cols].to_numpy()
    best = None
    for alpha in ([alpha_fixed] if alpha_fixed else fm.RIDGE_ALPHAS):
        est = fm.make_estimator("ridge", alpha).fit(Xf, Yf)
        p = fm.postprocess(group, est.predict(Xe))
        s = score(group, y_eval, p)[fm.selection_metric(group)]
        if best is None or s < best[0]:
            best = (s, alpha, est, p)
    _, info["ridge_alpha"], fitted["ridge"], preds["ridge"] = best
    rf = fm.make_estimator("random_forest").fit(Xf, Yf)
    fitted["random_forest"], preds["random_forest"] = rf, fm.postprocess(group, rf.predict(Xe))
    return preds, fitted, info


def choose(group: str, val_scores: dict[str, dict]) -> tuple[str, str]:
    """Pick the winner by validation score with the baseline-margin rule."""
    metric = fm.selection_metric(group)
    best_base = min(fm.BASELINES, key=lambda k: val_scores[k][metric])
    best_learned = min(fm.LEARNED, key=lambda k: val_scores[k][metric])
    if val_scores[best_learned][metric] <= (1 - fm.SELECTION_MARGIN) * val_scores[best_base][metric]:
        return best_learned, (f"{best_learned} beats best baseline ({best_base}) on validation "
                              f"{metric}: {val_scores[best_learned][metric]:.4g} vs {val_scores[best_base][metric]:.4g}")
    return best_base, (f"no learned model beat {best_base} by >= {fm.SELECTION_MARGIN:.0%} on validation "
                       f"{metric} (best learned {best_learned}: {val_scores[best_learned][metric]:.4g} vs "
                       f"{val_scores[best_base][metric]:.4g})")


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    setup_logging()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train, val, test = load_split("train"), load_split("validation"), load_split("test")
    features = pd.read_csv(PROCESSED_DIR / "feature_columns.csv")["feature"].tolist()
    for name, d in (("train", train), ("validation", val), ("test", test)):
        if d[features].isna().any().any():
            raise ValueError(f"{name} features contain NaN")
    series_idx = fm.index_by_time(load_merged_weather())
    trainval = pd.concat([train, val], ignore_index=True)

    clim_train = fm.compute_climatology(series_idx.loc[: train.timestamp.max()])
    clim_trainval = fm.compute_climatology(series_idx.loc[: val.timestamp.max()])

    val_rows, test_rows, hor_rows, selected, reasons, ridge_alpha = [], [], [], {}, {}, {}
    bundle_models: dict = {}
    for group in fm.GROUPS:
        logger.info("=== %s ===", group)
        cols = fm.group_target_columns(group)
        # 1) validation: fit on train
        vpreds, _, vinfo = evaluate_candidates(group, train, val, features, series_idx, clim_train)
        vscores = {k: score(group, val[cols].to_numpy(), p) for k, p in vpreds.items()}
        selected[group], reasons[group] = choose(group, vscores)
        ridge_alpha[group] = vinfo["ridge_alpha"]
        # 2) test: refit on train+val (alpha frozen from validation)
        tpreds, fitted, _ = evaluate_candidates(group, trainval, test, features, series_idx,
                                                clim_trainval, alpha_fixed=vinfo["ridge_alpha"])
        tscores = {k: score(group, test[cols].to_numpy(), p) for k, p in tpreds.items()}
        # Keep only the model actually used for inference (baselines need no fitted object).
        bundle_models[group] = {selected[group]: fitted[selected[group]]} if selected[group] in fm.LEARNED else {}
        for kind in fm.BASELINES + fm.LEARNED:
            for split, sc, preds, df in (("validation", vscores, vpreds, val), ("test", tscores, tpreds, test)):
                row = {"target": group, "model": kind, "selected": kind == selected[group], **sc[kind]}
                (val_rows if split == "validation" else test_rows).append(row)
                he = horizon_errors(group, df[cols].to_numpy(), preds[kind])
                hor_rows += [{"split": split, "target": group, "model": kind, "horizon_h": h,
                              "error": float(e)} for h, e in zip(HORIZONS, he)]
        logger.info("%s -> %s (%s)", group, selected[group], reasons[group])

    val_report, test_report = pd.DataFrame(val_rows), pd.DataFrame(test_rows)
    val_report.to_csv(REPORTS_DIR / "weather_model_validation.csv", index=False)
    test_report.to_csv(REPORTS_DIR / "weather_model_test.csv", index=False)
    pd.DataFrame(hor_rows).to_csv(REPORTS_DIR / "weather_horizon_metrics.csv", index=False)

    # Drift reference + explainability background (training+validation only)
    ref_df = pd.concat([series_idx.loc[: val.timestamp.max(), DRIFT_VARS]]).dropna()
    reference = {v: {"deciles": np.quantile(ref_df[v], np.linspace(0, 1, 11)).tolist(),
                     "min": float(ref_df[v].min()), "max": float(ref_df[v].max()),
                     "mean": float(ref_df[v].mean()), "std": float(ref_df[v].std())} for v in DRIFT_VARS}
    background = trainval[features].sample(n=min(150, len(trainval)), random_state=42).reset_index(drop=True)

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "groups": fm.GROUPS, "horizons": HORIZONS,
        "feature_columns": features,
        "selected_models": selected, "selection_reasons": reasons, "ridge_alpha": ridge_alpha,
        "models": bundle_models, "climatology": clim_trainval,
        "training_window": {"start": trainval.timestamp.min().isoformat(),
                            "end": trainval.timestamp.max().isoformat(),
                            "rows": int(len(trainval))},
        "test_window": {"start": test.timestamp.min().isoformat(), "end": test.timestamp.max().isoformat()},
        "test_metrics": {r["target"]: {k: r[k] for k in ("mae", "rmse", "r2", "circular_mae", "circular_rmse")
                                       if k in r and pd.notna(r[k])}
                         for r in test_rows if r["selected"]},
        "reference_stats": reference, "background": background,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
    (REPORTS_DIR / "weather_model_selection.json").write_text(json.dumps({
        "selected_models": selected, "selection_reasons": reasons, "ridge_alpha": ridge_alpha,
        "selection_metric": {g: fm.selection_metric(g) for g in fm.GROUPS},
        "selection_margin": fm.SELECTION_MARGIN, "feature_count": len(features),
        "training_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "note": "Selection uses validation data only; test data is reporting only."}, indent=2))
    write_markdown_report(val_report, test_report, selected, reasons)

    print("\nSELECTED MODELS"); print(json.dumps(selected, indent=2))
    print("\nTEST (all candidates)"); print(test_report.round(4).to_string(index=False))
    print(f"\nBundle saved: {MODEL_BUNDLE_PATH} ({MODEL_BUNDLE_PATH.stat().st_size/1e6:.1f} MB)")


def write_markdown_report(val_report, test_report, selected, reasons) -> None:
    def table(df):
        cols = ["target", "model", "mae", "rmse", "r2", "circular_mae"]
        d = df[cols].copy()
        d["model"] = [m + (" ✓" if s else "") for m, s in zip(d["model"], df["selected"])]
        return d.round(3).fillna("").to_markdown(index=False)
    lines = ["# Weather model comparison", "",
             "Generated by `python -m src.training.model_comparison`. Metrics are pooled over all 24 horizons "
             "(units: °C, mm, %, %, UV index, km/h, degrees). ✓ = selected on **validation**.", "",
             "## Selection (validation only)", ""]
    lines += [f"- **{g}** → `{selected[g]}` — {reasons[g]}" for g in fm.GROUPS]
    lines += ["", "## Validation results", "", table(val_report), "",
              "## Test results (refit on train+validation; reporting only)", "", table(test_report), "",
              "See `reports/target_investigation.md` for why precipitation / rain probability / wind speed "
              "metrics need careful interpretation."]
    (REPORTS_DIR / "weather_model_comparison.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
