
import requests
import pandas as pd
from pathlib import Path

BASE_URL = (
    "https://hawanama-152782825429.asia-south1.run.app"
    "/api/v1/cities/lahore/historical"
)

def fetch_historical_data(hours=48):
    response = requests.get(
        BASE_URL,
        params={"hours": hours},
        timeout=30
    )
    response.raise_for_status()
    return response.json()


def process_air_quality(data):
    readings = data.get("readings", [])

    records = []

    for reading in readings:
        records.append({
            "timestamp": reading["timestamp"],
            "pm25": reading["avg_pm25"],
            "aqi": reading["avg_aqi"],
            "temperature": reading.get("avg_temp"),
            "humidity": reading.get("avg_humidity")
        })

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("PAQI API returned no readings.")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

    df = (
        df.sort_values("timestamp")
        .drop_duplicates(subset="timestamp", keep="last")
        .reset_index(drop=True)
    )

    return df


def save_air_quality(df):
    output_path = (
        Path(__file__).resolve().parents[2]
        / "data" / "raw" / "paqi_lahore_historical.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df)} readings to {output_path}")


if __name__ == "__main__":
    data = fetch_historical_data(hours=48)
    df = process_air_quality(data)

    print("Rows:", len(df))
    print("Start:", df["timestamp"].min())
    print("End:", df["timestamp"].max())

    save_air_quality(df)
