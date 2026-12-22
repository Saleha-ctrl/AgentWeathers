
from pathlib import Path

import pandas as pd

from src.forecasting.forecast_pipeline import run_forecasts


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
FORECAST_PATH = OUTPUT_DIR / "forecasts.csv"


# --------------------------------------------------
# Save forecasts
# --------------------------------------------------

def save_forecasts():

    forecasts = run_forecasts()

    generated_at = pd.Timestamp.now(tz="UTC")
    forecast_timestamp = forecasts["timestamp"]

    records = []

    for metric, value in forecasts.items():

        if metric == "timestamp":
            continue

        records.append({
            "generated_at": generated_at,
            "forecast_timestamp": forecast_timestamp,
            "metric": metric,
            "predicted_value": value
        })

    new_forecasts = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if FORECAST_PATH.exists():

        existing_forecasts = pd.read_csv(FORECAST_PATH)

        updated_forecasts = pd.concat(
            [existing_forecasts, new_forecasts],
            ignore_index=True
        )

    else:
        updated_forecasts = new_forecasts

    updated_forecasts.to_csv(
        FORECAST_PATH,
        index=False
    )

    print("\nForecasts saved successfully.")
    print("File:", FORECAST_PATH)
    print("\nSaved forecasts:")
    print(new_forecasts.to_string(index=False))

    return new_forecasts


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    save_forecasts()
