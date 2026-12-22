from pathlib import Path
import joblib
import pandas as pd

from src.ingestion.live_data import fetch_live_data
from src.forecasting.live_features import create_live_features


# --------------------------------------------------
# Paths and saved models
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

aqi_model = joblib.load(MODELS_DIR / "aqi_xgboost.joblib")


# --------------------------------------------------
# Validate live data
# --------------------------------------------------

def prepare_live_data():

    df = fetch_live_data()

    if df.empty:
        raise ValueError("No live data received.")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

    df = (
        df.sort_values("timestamp")
        .drop_duplicates(subset="timestamp", keep="last")
        .reset_index(drop=True)
    )

    # Exclude future observations
    current_time = pd.Timestamp.now(tz="UTC")
    df = df[df["timestamp"] <= current_time].copy()

    if len(df) < 25:
        raise ValueError(
            "At least 25 hourly observations are required."
        )

    # Verify hourly continuity
    if not (
        df["timestamp"].diff().dropna()
        == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Live data contains missing or irregular hourly timestamps."
        )

    return df.reset_index(drop=True)


# --------------------------------------------------
# AQI forecast
# --------------------------------------------------

def forecast_aqi(X_live):

    feature_columns = aqi_model.get_booster().feature_names

    if feature_columns is None:
        raise ValueError(
            "AQI model does not contain saved feature names."
        )

    missing_columns = [
        col for col in feature_columns
        if col not in X_live.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing AQI features: {missing_columns}"
        )

    X = X_live[feature_columns]

    prediction = aqi_model.predict(X)[0]

    return float(prediction)


# --------------------------------------------------
# Persistence forecasts
# --------------------------------------------------

def forecast_persistence(df, target):

    if target not in df.columns:
        raise ValueError(f"Missing column: {target}")

    latest_value = df[target].iloc[-1]

    if pd.isna(latest_value):
        raise ValueError(f"Latest value for {target} is missing.")

    return float(latest_value)


# --------------------------------------------------
# Wind direction forecast
# --------------------------------------------------

def forecast_wind_direction(df):

    direction = forecast_persistence(
        df, "wind_direction"
    )

    return direction % 360


# --------------------------------------------------
# Run forecasts
# --------------------------------------------------

def run_forecasts():

    # Fetch live observations once
    live_df = prepare_live_data()

    # Generate the latest feature row
    X_live = create_live_features(live_df)

    latest_timestamp = live_df["timestamp"].iloc[-1]
    forecast_timestamp = (
        latest_timestamp + pd.Timedelta(hours=24)
    )

    forecasts = {
        "timestamp": forecast_timestamp,
        "aqi": forecast_aqi(X_live),
        "temperature": forecast_persistence(live_df, "temp"),
        "precipitation": forecast_persistence(
            live_df, "precipitation"
        ),
        "rain_probability": forecast_persistence(
            live_df, "rain_probability"
        ),
        "humidity": forecast_persistence(live_df, "humidity"),
        "uv_index": forecast_persistence(live_df, "uv_index"),
        "wind_speed": forecast_persistence(
            live_df, "wind_speed"
        ),
        "wind_direction": forecast_wind_direction(live_df)
    }

    return forecasts


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    results = run_forecasts()

    print("\n24-Hour Weather Forecast")
    print("-" * 40)

    for metric, value in results.items():

        if metric == "timestamp":
            print(f"{metric}: {value}")

        else:
            print(f"{metric}: {value:.2f}")
