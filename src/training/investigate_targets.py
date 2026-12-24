"""Investigate why precipitation, rain probability and wind speed score poorly.

Produces ``reports/target_investigation.md`` with numbers computed from data:
  1. Regime statistics per split (is the test target even variable?)
  2. Rain-event skill (Brier score vs actual precipitation > 0.1 mm)
  3. Rolling-origin cross-validation (expanding window, 24 h purge) which uses
     the whole May-Nov record instead of one 638-row test window.

Run:  python -m src.training.investigate_targets
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from src.config import HORIZONS, PROCESSED_DIR, REPORTS_DIR, setup_logging
from src.features.preprocessing import load_merged_weather, target_col
from src.training import forecast_models as fm
from src.training.metrics import brier_score
from src.training.model_comparison import evaluate_candidates, load_split, score

RAIN_MM = 0.1
FOCUS = ["precipitation", "rain_probability", "wind_speed"]


def regime_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, d in splits.items():
        rows.append({"split": name, "from": d.timestamp.min().date(), "to": d.timestamp.max().date(),
                     "rain_hours(>0.1mm)": int((d.precipitation_target > RAIN_MM).sum()),
                     "rain_frac_%": round(100 * (d.precipitation_target > RAIN_MM).mean(), 2),
                     "precip_target_var": float(d.precipitation_target.var()),
                     "rain_prob_mean_%": round(d.rain_probability_target.mean(), 2),
                     "wind_speed_std": round(d.wind_speed_target.std(), 2),
                     "temp_mean": round(d.temp_target.mean(), 1)})
    return pd.DataFrame(rows)


def rain_event_skill(df, preds_by_model, base_rate) -> pd.DataFrame:
    """Brier score of rain-probability forecasts against observed rain occurrence."""
    outcome = np.column_stack([(df[target_col("precipitation", h)] > RAIN_MM).to_numpy() for h in HORIZONS])
    rows = [{"forecast": "climatological base rate", "brier": brier_score(np.full(outcome.shape, base_rate), outcome)}]
    for name, p in preds_by_model.items():
        rows.append({"forecast": name, "brier": brier_score(np.clip(p, 0, 100) / 100, outcome)})
    out = pd.DataFrame(rows)
    out["skill_vs_base_rate"] = 1 - out["brier"] / out["brier"].iloc[0]
    out["events"] = int(outcome.sum()); out["samples"] = int(outcome.size)
    return out


def rolling_cv(model_df: pd.DataFrame, features, series_idx, alphas, n_folds=4) -> pd.DataFrame:
    """Expanding-window CV; each fold = next block of the series, 24 h purge before it."""
    n = len(model_df)
    start = int(n * 0.40)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    rows = []
    for k in range(n_folds):
        fit = model_df.iloc[: edges[k]]
        ev = model_df.iloc[edges[k] + 24: edges[k + 1]]
        clim = fm.compute_climatology(series_idx.loc[: fit.timestamp.max()])
        for g in FOCUS:
            preds, _, _ = evaluate_candidates(g, fit, ev, features, series_idx, clim, alpha_fixed=alphas[g])
            cols = fm.group_target_columns(g)
            for model, p in preds.items():
                sc = score(g, ev[cols].to_numpy(), p)
                rows.append({"fold": k + 1, "period": f"{ev.timestamp.min().date()}..{ev.timestamp.max().date()}",
                             "target": g, "model": model, "mae": sc["mae"], "rmse": sc["rmse"]})
    return pd.DataFrame(rows)


def main() -> None:
    warnings.filterwarnings("ignore")
    setup_logging()
    train, val, test = (load_split(n) for n in ("train", "validation", "test"))
    model_df = load_split("model_df")
    features = pd.read_csv(PROCESSED_DIR / "feature_columns.csv")["feature"].tolist()
    series_idx = fm.index_by_time(load_merged_weather())
    sel = json.loads((REPORTS_DIR / "weather_model_selection.json").read_text())
    alphas = sel["ridge_alpha"]

    md = ["# Target investigation: precipitation, rain probability, wind speed", "",
          "All numbers below were computed by `python -m src.training.investigate_targets`.", "",
          "## 1. Regime statistics per split", "",
          "R² compares errors with the variance of the target inside the evaluated window. "
          "If that window is almost constant, R² explodes to large negative values even when absolute errors are tiny.", "",
          regime_table({"train": train, "validation": val, "test": test}).to_markdown(index=False), ""]

    # 2. rain-event skill on validation (test has too few events)
    clim_tr = fm.compute_climatology(series_idx.loc[: train.timestamp.max()])
    vpreds, _, _ = evaluate_candidates("rain_probability", train, val, features, series_idx, clim_tr,
                                       alpha_fixed=alphas["rain_probability"])
    base_rate = float(np.mean([(train[target_col("precipitation", h)] > RAIN_MM).mean() for h in HORIZONS]))
    ev = rain_event_skill(val, {f"{k} (predicted rain_probability)": vpreds[k] for k in
                                ("persistence", "ridge", "random_forest")}, base_rate)
    md += ["## 2. Does the predicted rain probability help predict actual rain? (validation)", "",
           f"Outcome = observed precipitation > {RAIN_MM} mm at the target hour. "
           "`rain_probability` itself is Open-Meteo's *forecast* value (not an observation), so this check "
           "compares it with what actually happened. Skill > 0 means better than always predicting the training base rate.", "",
           ev.round(4).to_markdown(index=False), ""]

    # 3. rolling-origin CV
    cv = rolling_cv(model_df, features, series_idx, alphas)
    cv.to_csv(REPORTS_DIR / "target_investigation_cv.csv", index=False)
    summary = cv.pivot_table(index=["target", "model"], values=["mae", "rmse"], aggfunc=["mean", "std"]).round(4)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    md += ["## 3. Rolling-origin cross-validation (4 expanding folds over the whole record)", "",
           "Fold test windows differ in weather regime (monsoon vs. dry autumn), so the spread between folds "
           "is itself a finding.", "", summary.reset_index().to_markdown(index=False), ""]
    wins = (cv.loc[cv.groupby(["fold", "target"])["mae"].idxmin()].groupby(["target", "model"]).size()
            .rename("folds_won_on_mae").reset_index())
    md += ["Folds won (lowest MAE):", "", wins.to_markdown(index=False), "",
           "## 4. Interpretation", "",
           "* **Precipitation** is zero-inflated and bursty; the test window contains almost no rain, so R² there is "
           "not meaningful. MAE rewards predicting 0, so selection uses RMSE for this target.",
           "* **Rain probability** targets are provider-forecast values. A model built only from past observations "
           "cannot reproduce numerical-weather-prediction guidance; see the Brier skill table for real rain skill.",
           f"* **Wind speed**: lag-24 h autocorrelation is {series_idx['wind_speed'].autocorr(24):.2f} "
           f"(temperature: {series_idx['temp'].autocorr(24):.2f}, humidity: {series_idx['humidity'].autocorr(24):.2f}), "
           "so there is little persistent signal 24 h ahead and R² stays near zero for every candidate. "
           "The ML model reduces MAE versus baselines but should not be presented as a skilful forecast.",
           "* For operational use, the Open-Meteo provider forecast is shown beside the ML forecast; "
           "its accuracy cannot be verified offline here and is evaluated over time via the forecast log "
           "(`src/monitoring/performance.py`)."]
    (REPORTS_DIR / "target_investigation.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
