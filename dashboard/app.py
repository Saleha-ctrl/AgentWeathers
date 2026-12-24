
"""AgentWeathers Streamlit dashboard.

Run from the project root:
    streamlit run dashboard/app.py

Data sources:
    Live APIs - Open-Meteo / PAQI.
    Replay snapshot - stored data from 11-13 Dec 2026 (not current).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.agents.graph import run_workflow  # noqa: E402
from src.agents.report import LOCAL_TZ  # noqa: E402
from src.config import DECISION_LOG_PATH, DRIFT_LOG_PATH, REPORTS_DIR, env  # noqa: E402
from src.utils.wind import degrees_to_compass  # noqa: E402


REPLAY_FILE = ROOT / "tests" / "fixtures" / "live_weather_sample.csv"
REPLAY_NOW = "2026-12-13T13:30:00Z"

LEVEL_ICON = {"severe": "🔴", "warning": "🟠", "info": "🔵"}

METRICS = [
    ("temp", "Temperature", "°C"),
    ("precipitation", "Precipitation", "mm"),
    ("rain_probability", "Rain probability", "%"),
    ("humidity", "Humidity", "%"),
    ("uv_index", "UV index", ""),
    ("wind_speed", "Wind speed", "km/h"),
]

st.set_page_config(
    page_title="AgentWeathers — Lahore",
    page_icon="🌦️",
    layout="wide",
)


# ------------------------------------------------------------------
# Backend
# ------------------------------------------------------------------

def make_forecast_fn(mode: str):
    """Forecast function for live APIs or the replay snapshot."""
    if mode == "replay":
        from src.forecasting.forecast_pipeline import run_forecasts
        from src.forecasting.ml_forecast import load_bundle
        from src.aqi.pipeline import get_aqi_status

        live = pd.read_csv(REPLAY_FILE)

        def fn(now=None):
            aqi_status = get_aqi_status(
                now=REPLAY_NOW,
                fetch_observed=lambda: None,
                fetch_modeled=lambda: (
                    _ for _ in ()
                ).throw(RuntimeError("offline replay")),
            )
            return run_forecasts(
                now=REPLAY_NOW,
                live_df=live,
                bundle=load_bundle(),
                aqi_status=aqi_status,
            )

        return fn

    return None


def run_backend(mode: str) -> dict:
    kwargs = {"forecast_fn": make_forecast_fn(mode)} if mode == "replay" else {}
    return run_workflow(use_llm=True, **kwargs)


def to_local(series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_convert(LOCAL_TZ)


def records_df(records):
    if not records:
        return None

    df = pd.DataFrame(records)
    df["local_time"] = to_local(df["forecast_time"])
    return df


# ------------------------------------------------------------------
# Charts
# ------------------------------------------------------------------

def line_chart(metric, label, unit, ml, provider, primary):
    fig = go.Figure()

    if provider is not None:
        fig.add_scatter(
            x=provider["local_time"],
            y=provider[metric],
            name="Open-Meteo",
            mode="lines+markers",
            line=dict(
                color="#2f855a",
                width=3 if primary == "provider" else 1.5,
                dash="solid" if primary == "provider" else "dot",
            ),
        )

    if ml is not None:
        fig.add_scatter(
            x=ml["local_time"],
            y=ml[metric],
            name="ML / baseline",
            mode="lines+markers",
            line=dict(
                color="#2b6cb0",
                width=3 if primary == "ml" else 1.5,
                dash="solid" if primary == "ml" else "dot",
            ),
        )

    fig.update_layout(
        title=f"{label} ({unit})" if unit else label,
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=-0.25),
        xaxis_title=f"Time ({LOCAL_TZ})",
    )
    return fig


def wind_chart(ml, provider, primary):
    df = (
        provider if primary == "provider" and provider is not None
        else ml if ml is not None
        else provider
    )

    fig = go.Figure()

    fig.add_bar(
        x=df["local_time"],
        y=df["wind_speed"],
        name="Wind speed (km/h)",
        marker_color="#718096",
    )

    fig.add_scatter(
        x=df["local_time"],
        y=df["wind_direction"],
        name="Direction (°)",
        yaxis="y2",
        mode="markers",
        marker=dict(color="#dd6b20", size=8),
        text=[degrees_to_compass(d) for d in df["wind_direction"]],
        hovertemplate="%{y:.0f}° %{text}",
    )

    fig.update_layout(
        title="Wind speed and direction",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        yaxis=dict(title="km/h"),
        yaxis2=dict(
            title="degrees",
            overlaying="y",
            side="right",
            range=[0, 360],
        ),
        legend=dict(orientation="h", y=-0.25),
    )

    return fig


# ------------------------------------------------------------------
# Dashboard header and controls
# ------------------------------------------------------------------

st.title("🌦️ AgentWeathers — Lahore")
st.caption(
    "Your 24-hour weather and air-quality outlook."
)

with st.sidebar:
    st.header("Controls")

    default_mode = env("AGENTWEATHER_SOURCE", "live")

    mode_label = st.radio(
        "Data source",
        ["Live APIs", "Replay snapshot (old data, offline)"],
        index=0 if default_mode == "live" else 1,
    )

    mode = "live" if mode_label.startswith("Live") else "replay"

    refresh = st.button(
        "🔄 Refresh forecast",
        width="stretch",
    )

    st.caption("All timestamps are shown in Pakistan Standard Time (UTC+5).")


if (
    refresh
    or "state" not in st.session_state
    or st.session_state.get("mode") != mode
):
    with st.spinner("Updating weather forecast..."):
        st.session_state["state"] = run_backend(mode)
        st.session_state["mode"] = mode


state = st.session_state["state"]
fc = state.get("forecast")
report = state.get("report", {})

if mode == "replay":
    st.warning(
        "REPLAY MODE: Stored data from 11–13 Dec 2026. "
        "These are not current weather conditions."
    )

if state.get("errors"):
    with st.expander(
        f"⚠️ {len(state['errors'])} issue(s) during this run",
        expanded=not fc,
    ):
        for error in state["errors"]:
            st.write("•", error)

if not fc:
    st.error(
        "No forecast could be produced. "
        "Please check the data sources and Monitoring section."
    )

ml = records_df(fc.get("ml")) if fc else None
provider = records_df(fc.get("provider")) if fc else None

primary = state.get("primary_source")
aqi = (fc or {}).get("aqi") or {}

# ------------------------------------------------------------------
# Main navigation
# ------------------------------------------------------------------

tab_over, tab_charts, tab_aqi, tab_advanced = st.tabs(
    [
        "🏠 Overview",
        "📈 Forecast",
        "🌫️ Air Quality",
        "⚙️ Advanced",
    ]
)


# ------------------------------------------------------------------
# 1. Overview
# ------------------------------------------------------------------

with tab_over:

    cur = (fc or {}).get("current")

    if cur:
        st.subheader("Current weather")

        st.caption(
            "Latest available weather values. "
            "These are forecast-endpoint values, not verified station measurements."
        )

        cols = st.columns(6)

        values = [
            ("Temperature", f"{cur['temp']:.1f} °C"),
            ("Humidity", f"{cur['humidity']:.0f}%"),
            ("Rain probability", f"{cur['rain_probability']:.0f}%"),
            ("UV index", f"{cur['uv_index']:.1f}"),
            ("Wind speed", f"{cur['wind_speed']:.1f} km/h"),
            (
                "Wind direction",
                f"{cur['wind_direction']:.0f}° "
                f"{degrees_to_compass(cur['wind_direction'])}",
            ),
        ]

        for col, (label, value) in zip(cols, values):
            col.metric(label, value)

    st.divider()

    # AQI overview
    obs = aqi.get("observed", {})

    st.subheader("Air quality")

    if obs.get("available"):
        col1, col2 = st.columns(2)

        col1.metric(
            "Observed AQI",
            f"{obs['value']:.0f}",
            obs["category"],
            delta_color="off",
        )

        col2.write(
            f"Measurement source: **{obs['source']}**"
        )
        col2.write(
            f"Last measured: {obs['timestamp']}"
        )

        if not obs.get("fresh"):
            st.warning(
                "The latest AQI measurement is stale. "
                "Check the Air Quality section for details."
            )
    else:
        st.info(
            f"Observed AQI unavailable: "
            f"{obs.get('reason', 'No measurement available.')}"
        )

    st.divider()

    # Alerts
    st.subheader("Weather alerts")

    alerts = state.get("alerts", [])

    if alerts:
        for alert in alerts:
            icon = LEVEL_ICON.get(alert.get("level"), "•")
            st.write(
                f"{icon} **{alert['level'].upper()}** — "
                f"{alert['message']}"
            )
    else:
        st.success(
            "No threshold alerts for the next 24 hours."
        )

    st.divider()

    # Weather report
    st.subheader("Weather report")

    summary = report.get("summary")

    if summary:
        st.write(summary)
    else:
        st.info("No weather report is available yet.")


# ------------------------------------------------------------------
# 2. Forecast
# ------------------------------------------------------------------

with tab_charts:

    if ml is None and provider is None:
        st.warning("No forecast available.")
    else:
        st.caption(
            "Compare the ML/baseline forecast with the Open-Meteo forecast."
        )

        for i in range(0, len(METRICS), 2):
            col1, col2 = st.columns(2)

            for col, (metric, label, unit) in zip(
                (col1, col2),
                METRICS[i:i + 2],
            ):
                col.plotly_chart(
                    line_chart(
                        metric,
                        label,
                        unit,
                        ml,
                        provider,
                        primary,
                    ),
                    width="stretch",
                )

        st.plotly_chart(
            wind_chart(ml, provider, primary),
            width="stretch",
        )

        with st.expander("View forecast data tables"):
            for name, df in (
                ("ML / baseline model", ml),
                ("Open-Meteo provider", provider),
            ):
                if df is not None:
                    st.markdown(f"**{name}**")

                    st.dataframe(
                        df.drop(
                            columns=["forecast_time", "source"],
                            errors="ignore",
                        ).round(2),
                        width="stretch",
                    )


# ------------------------------------------------------------------
# 3. Air Quality
# ------------------------------------------------------------------

with tab_aqi:

    obs = aqi.get("observed", {})
    mod = aqi.get("modeled_forecast", {})
    mlq = aqi.get("ml_forecast", {})

    st.subheader("Observed AQI")

    if obs.get("available"):

        st.metric(
            "AQI",
            f"{obs['value']:.0f}",
            obs["category"],
            delta_color="off",
        )

        st.caption(
            f"Source: {obs['source']} · "
            f"Measured: {obs['timestamp']} · "
            f"{obs['age_hours']} hours ago"
        )

        if obs.get("fresh"):
            st.success("Latest observation is fresh.")
        else:
            st.warning(
                f"Measurement is stale: {obs.get('reason', '')}"
            )

        if obs.get("note"):
            st.caption(obs["note"])

    else:
        st.warning(
            f"Observed AQI unavailable: "
            f"{obs.get('reason', 'unknown')}"
        )

    st.divider()

    st.subheader("Modeled AQI forecast")

    st.caption(
        "Estimated AQI for the next 24 hours. "
        "These values are model estimates, not sensor measurements."
    )

    if mod.get("available"):

        mdf = pd.DataFrame(mod["values"])
        mdf["local_time"] = to_local(mdf["forecast_time"])

        fig = go.Figure(
            go.Scatter(
                x=mdf["local_time"],
                y=mdf["aqi"],
                mode="lines+markers",
                line=dict(color="#805ad5"),
                name="Modeled AQI",
            )
        )

        fig.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="US AQI",
        )

        st.plotly_chart(fig, width="stretch")

        st.caption(
            mod["source"]
            + ". Model estimates can differ from ground sensors."
        )

    else:
        st.info(
            f"Modeled AQI unavailable: "
            f"{mod.get('reason', 'unknown')}"
        )

    st.divider()

    st.subheader("Supervised ML AQI forecast")

    if mlq.get("available"):
        st.write(mlq)
    else:
        st.info(
            mlq.get("reason", "Supervised ML AQI forecast is not available.")
        )

    readiness = aqi.get("readiness", {})

    if readiness:
        with st.expander("AQI model readiness"):

            st.write(
                f"Archived observations: {readiness['observations']}"
            )

            st.write(
                f"Archive span: {readiness['span_days']} days"
            )

            st.write(
                "Training requires at least "
                f"{readiness['thresholds']['min_observations']} readings "
                f"over {readiness['thresholds']['min_span_days']} days."
            )


# ------------------------------------------------------------------
# 4. Advanced
# ------------------------------------------------------------------

with tab_advanced:

    adv_model, adv_mon, adv_xai = st.tabs(
        [
            "Models & Data",
            "Monitoring & Agents",
            "Explainability",
        ]
    )

    # --------------------------------------------------------------
    # Models and data
    # --------------------------------------------------------------

    with adv_model:

        meta = (fc or {}).get("ml_meta")

        st.subheader("Model information")

        if meta:

            selected = pd.DataFrame({
                "Target": list(meta["models"]),
                "Selected model": list(meta["models"].values()),
            })

            st.dataframe(
                selected,
                hide_index=True,
                width="stretch",
            )

            st.caption(
                f"Training period: "
                f"{meta['training_window']['start'][:10]} → "
                f"{meta['training_window']['end'][:10]} "
                f"({meta['training_window']['rows']} hourly rows)."
            )

            st.caption(
                f"Bundle created: {meta['bundle_created_at']} · "
                f"{meta['kind']}"
            )
        else:
            st.info("Model information is unavailable.")

        st.divider()

        st.subheader("Held-out test performance")

        performance_path = REPORTS_DIR / "weather_model_test.csv"

        if performance_path.exists():

            test_results = pd.read_csv(performance_path)

            st.dataframe(
                test_results[
                    test_results["selected"]
                ].drop(columns=["selected"]).round(3),
                hide_index=True,
                width="stretch",
            )

        else:
            st.info("Model performance report is unavailable.")

        st.caption(
            "The test window 26 Oct–21 Nov 2026 contained almost no rain. "
            "Precipitation and rain R² values may therefore be misleading. "
            "See reports/target_investigation.md."
        )

        st.divider()

        st.subheader("Data freshness")

        result = state.get("result", {})
        weather = (result.get("freshness") or {}).get("weather", {})

        st.write(
            f"Weather: latest observation {weather.get('latest')} · "
            f"age {weather.get('age_hours')} hours · "
            f"{'Fresh' if weather.get('is_fresh') else 'Not fresh'}"
        )

        if obs.get("available"):

            st.write(
                f"AQI: latest observation {obs['timestamp']} · "
                f"age {obs['age_hours']} hours · "
                f"{'Fresh' if obs['fresh'] else 'Not fresh'}"
            )

        from src.store.hopsworks_store import status as hw_status

        hw = hw_status()

        st.write(
            f"Hopsworks: "
            f"{'Connected' if hw['connected'] else 'Not connected'}"
        )

        st.caption(hw["message"])

    # --------------------------------------------------------------
    # Monitoring and agents
    # --------------------------------------------------------------

    with adv_mon:

        drift = state.get("drift", {})
        input_drift = drift.get("input", {})

        st.subheader("Input drift")

        badge = {
            "stable": "🟢",
            "moderate": "🟡",
            "drift": "🔴",
        }.get(input_drift.get("status"), "⚪")

        st.write(
            f"{badge} **{input_drift.get('status', 'n/a')}** — "
            f"{input_drift.get('message', '')}"
        )

        if input_drift.get("features"):

            st.dataframe(
                pd.DataFrame(input_drift["features"]),
                hide_index=True,
                width="stretch",
            )

            st.caption(input_drift.get("caveat", ""))

        st.divider()

        st.subheader("Realised forecast performance")

        performance = drift.get("performance", {})

        st.write(
            f"**{performance.get('status', 'n/a')}** — "
            f"{performance.get('message', '')}"
        )

        if performance.get("results"):

            st.dataframe(
                pd.DataFrame(performance["results"]).round(3),
                hide_index=True,
                width="stretch",
            )

        st.divider()

        st.subheader("Agent activity")

        traces = state.get("trace", [])

        if traces:

            trace_df = pd.DataFrame([
                {
                    "Agent": item["agent"],
                    "Node": item["node"],
                    "Status": item["status"],
                    "Duration (ms)": item["duration_ms"],
                    "Decision": item.get("decision"),
                    "Error": item.get("error"),
                }
                for item in traces
            ])

            st.dataframe(
                trace_df,
                hide_index=True,
                width="stretch",
            )

        else:
            st.info("No agent execution records available.")

        st.divider()

        st.subheader("Decision and drift logs")

        col1, col2 = st.columns(2)

        for col, path, title in (
            (col1, DECISION_LOG_PATH, "Decision log"),
            (col2, DRIFT_LOG_PATH, "Drift events"),
        ):

            with col:
                st.markdown(f"**{title}**")

                if path.exists():

                    lines = (
                        path.read_text(encoding="utf-8")
                        .strip()
                        .splitlines()[-10:]
                    )

                    if lines:
                        col.json([json.loads(line) for line in lines])
                    else:
                        st.caption("No entries yet.")

                else:
                    st.caption("No entries yet.")

    # --------------------------------------------------------------
    # Explainability
    # --------------------------------------------------------------

    with adv_xai:

        from src.explain.explainer import explain_shap, top_features
        from src.forecasting.ml_forecast import (
            build_inference_features,
            load_bundle,
        )
        from src.training import forecast_models as fm

        st.subheader("Model explainability")

        st.caption(
            "SHAP explains how input features contribute to a model forecast. "
            "Rule-based baselines do not have learned parameters."
        )

        try:

            bundle = load_bundle()

            group = st.selectbox(
                "Forecast target",
                fm.GROUPS,
                format_func=lambda g: (
                    f"{g} [{bundle['selected_models'][g]}]"
                ),
            )

            horizon = st.slider(
                "Forecast horizon (hours ahead)",
                1,
                24,
                24,
            )

            history = state.get("result", {}).get("history")

            if history is None:

                st.info(
                    "No usable history is available for an explanation."
                )

            else:

                X = build_inference_features(
                    history,
                    bundle["feature_columns"],
                    pd.Timestamp(history["timestamp"].iloc[-1]),
                )

                explanation = explain_shap(
                    bundle,
                    group,
                    X,
                    horizon,
                )

                if not explanation["supported"]:

                    st.info(
                        f"{explanation['model']}: "
                        f"{explanation['reason']}"
                    )

                else:

                    top = top_features(
                        explanation,
                        0,
                        10,
                    ).iloc[::-1]

                    fig = go.Figure(
                        go.Bar(
                            x=top["contribution"],
                            y=top["feature"],
                            orientation="h",
                            marker_color=[
                                "#c53030" if value < 0 else "#2b6cb0"
                                for value in top["contribution"]
                            ],
                        )
                    )

                    fig.update_layout(
                        height=360,
                        margin=dict(l=10, r=10, t=30, b=10),
                        title="Feature contributions (SHAP)",
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch",
                    )

                    st.caption(
                        f"Base value: {explanation['base_value']:.3f} · "
                        f"Additivity error: "
                        f"{explanation['additivity_max_error']:.1e}"
                    )

                    st.caption(
                        "Inputs may be outside the training distribution. "
                        "Check the Monitoring section."
                    )

            for image_path in sorted(
                (REPORTS_DIR / "explainability").glob(
                    f"{group}_*_h24_shap.png"
                )
            )[:1]:

                st.image(
                    str(image_path),
                    caption="Global importance on the training sample",
                )

        except Exception as exc:  # noqa: BLE001
            st.warning(
                f"Explainability unavailable: {exc}"
            )
