import pandas as pd

from src.ingestion.live_data import fetch_live_data
from src.features.preprocessing import create_features


def create_live_features(live_df=None):

    # Fetch fresh weather and air-quality data

    if live_df.empty:
        raise ValueError("No live data received.")

    # Convert timestamps to UTC
    live_df["timestamp"] = pd.to_datetime(
        live_df["timestamp"],
        utc=True
    )

    # Remove duplicate timestamps and sort chronologically
    live_df = (
        live_df.sort_values("timestamp")
        .drop_duplicates(subset="timestamp", keep="last")
        .reset_index(drop=True)
    )

    # Exclude future timestamps
    current_time = pd.Timestamp.now(tz="UTC")
    live_df = live_df[live_df["timestamp"] <= current_time].copy()

    if live_df.empty:
        raise ValueError("No current or historical observations available.")

    # Verify hourly continuity
    if not (
        live_df["timestamp"].diff().dropna()
        == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Live data contains missing or irregular hourly timestamps."
        )

    # Generate shared features
    live_features_df = create_features(live_df)

    # Select the latest row with complete features
    live_features_df = live_features_df.dropna().copy()

    if live_features_df.empty:
        raise ValueError(
            "Not enough complete live data to generate features."
        )

    latest_row = live_features_df.tail(1).copy()

    # Remove columns that are not model input features
    X_live = latest_row.drop(
        columns=["timestamp", "hour", "wind_direction"]
    )

    # Save the latest live feature row
    output_path = "data/processed/live_features.csv"

    X_live.to_csv(output_path, index=False)

    print("Live feature shape:", X_live.shape)
    print("\nLatest feature timestamp:")
    print(latest_row["timestamp"].iloc[0])

    print("\nLive input features:")
    print(X_live.to_string(index=False))

    print("\nMissing values:")
    print(X_live.isnull().sum())

    return X_live


if __name__ == "__main__":

    X_live = create_live_features()
