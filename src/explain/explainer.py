"""SHAP / LIME explanations for the *models actually used* in the bundle.

Only learned models (Ridge, Random Forest) can be explained this way. Groups
that use a rule-based baseline (persistence, seasonal naive, climatology) are
reported as "not applicable" with a plain-language description of the rule;
no feature importances are fabricated for them.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR
from src.training import forecast_models as fm

logger = logging.getLogger(__name__)
RULES = {
    "persistence": "Forecast = latest observed value (no learned parameters).",
    "seasonal_naive_24h": "Forecast = value observed at the same hour on the previous day (no learned parameters).",
    "hourly_climatology": "Forecast = average value for that hour of day in the training period (no learned parameters).",
}


def output_index(group: str, horizon: int, component: str = "sin") -> int:
    if not 1 <= horizon <= 24:
        raise ValueError("horizon must be between 1 and 24")
    offset = 24 if (group == "wind_direction" and component == "cos") else 0
    return offset + horizon - 1


def _model_and_name(bundle: dict, group: str):
    name = bundle["selected_models"][group]
    if name in fm.BASELINES:
        return name, None
    return name, bundle["models"][group][name]


def _shap_values(name, model, X: pd.DataFrame, background: pd.DataFrame, idx: int):
    """Return (values[n, features], base_value, predictions[n]) for one output."""
    import shap
    if name == "ridge":
        scaler, ridge = model.named_steps["scaler"], model.named_steps["model"]
        Xs, Bs = scaler.transform(X), scaler.transform(background.head(100))
        coef, intercept = ridge.coef_[idx], float(np.atleast_1d(ridge.intercept_)[idx])
        expl = shap.LinearExplainer((coef, intercept), Bs)
        vals = np.asarray(expl.shap_values(Xs))
        base = float(np.ravel(expl.expected_value)[0])
    else:
        expl = shap.TreeExplainer(model)
        raw = expl.shap_values(X, check_additivity=False)
        arr = np.asarray(raw) if not isinstance(raw, list) else np.stack(raw, axis=-1)
        vals = arr[..., idx] if arr.ndim == 3 else arr
        ev = np.ravel(expl.expected_value)
        base = float(ev[idx] if ev.size > 1 else ev[0])
    return vals, base, model.predict(X)[:, idx]


def explain_shap(bundle: dict, group: str, X: pd.DataFrame, horizon: int = 24, component: str = "sin") -> dict:
    """Per-feature SHAP contributions for rows ``X`` (training feature columns)."""
    name, model = _model_and_name(bundle, group)
    if model is None:
        return {"supported": False, "group": group, "model": name, "reason": RULES[name]}
    X = X[bundle["feature_columns"]]
    idx = output_index(group, horizon, component)
    vals, base, pred = _shap_values(name, model, X, bundle["background"][bundle["feature_columns"]], idx)
    return {"supported": True, "method": "shap", "group": group, "model": name, "horizon": horizon,
            "component": component if group == "wind_direction" else None, "values": vals,
            "base_value": base, "predictions_raw": pred, "features": list(X.columns),
            "additivity_max_error": float(np.max(np.abs(base + vals.sum(axis=1) - pred)))}


def top_features(explanation: dict, row: int = 0, k: int = 8) -> pd.DataFrame:
    """Largest contributions for one row, signed."""
    if not explanation.get("supported"):
        return pd.DataFrame(columns=["feature", "contribution"])
    s = pd.Series(explanation["values"][row], index=explanation["features"])
    return (s.reindex(s.abs().sort_values(ascending=False).index).head(k)
            .rename("contribution").rename_axis("feature").reset_index())


def global_importance(bundle: dict, group: str, horizon: int = 24, component: str = "sin") -> pd.DataFrame:
    """Mean |SHAP| over the stored training background sample."""
    ex = explain_shap(bundle, group, bundle["background"], horizon, component)
    if not ex["supported"]:
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    return (pd.DataFrame({"feature": ex["features"], "mean_abs_shap": np.abs(ex["values"]).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def explain_lime(bundle: dict, group: str, x_row: pd.DataFrame, horizon: int = 24,
                 component: str = "sin", num_features: int = 8, seed: int = 0) -> dict:
    """LIME explanation of one prediction for a learned model."""
    name, model = _model_and_name(bundle, group)
    if model is None:
        return {"supported": False, "group": group, "model": name, "reason": RULES[name]}
    from lime.lime_tabular import LimeTabularExplainer
    cols = bundle["feature_columns"]
    idx = output_index(group, horizon, component)
    explainer = LimeTabularExplainer(bundle["background"][cols].to_numpy(), feature_names=cols,
                                     mode="regression", random_state=seed, discretize_continuous=True)
    predict = lambda a: model.predict(pd.DataFrame(a, columns=cols))[:, idx]  # noqa: E731
    exp = explainer.explain_instance(x_row[cols].iloc[0].to_numpy(), predict, num_features=num_features, num_samples=1500)
    return {"supported": True, "method": "lime", "group": group, "model": name, "horizon": horizon,
            "weights": exp.as_list(), "local_prediction": float(exp.local_pred[0]) if hasattr(exp.local_pred, "__len__") else float(exp.local_pred)}


def save_global_reports(bundle: dict, horizons=(6, 24)) -> list:
    """Write CSV + PNG global importance for every learned group in the bundle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = REPORTS_DIR / "explainability"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for group in fm.GROUPS:
        if bundle["selected_models"][group] in fm.BASELINES:
            continue
        for h in horizons:
            imp = global_importance(bundle, group, h)
            if imp.empty:
                continue
            base = f"{group}_{bundle['selected_models'][group]}_h{h:02d}"
            imp.to_csv(out_dir / f"{base}_shap.csv", index=False)
            top = imp.head(12).iloc[::-1]
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(top["feature"], top["mean_abs_shap"], color="#2b6cb0")
            ax.set_title(f"{group} +{h}h — {bundle['selected_models'][group]} (mean |SHAP|)")
            fig.tight_layout(); fig.savefig(out_dir / f"{base}_shap.png", dpi=110); plt.close(fig)
            written.append(base)
    (out_dir / "README.txt").write_text(
        "Global SHAP importance for the learned models in the bundle, computed on the stored training "
        "background sample. Groups using rule-based baselines have no learned parameters and are omitted.\n")
    return written


if __name__ == "__main__":
    from src.config import setup_logging
    from src.forecasting.ml_forecast import load_bundle
    setup_logging()
    b = load_bundle()
    print("Wrote:", save_global_reports(b))
