import pandas as pd

from src.ingestion.live_weather import (
    fetch_live_weather,
    process_live_weather
)

from src.ingestion.paqi import (
    fetch_historical_data,
    process_air_quality
)


def fetch_live_data():

    weather_data = fetch_live_weather()
    weather_df = process_live_weather(weather_data)

    air_quality_data = fetch_historical_data(hours=48)
    air_quality_df = process_air_quality(air_quality_data)

    live_df = pd.merge(
        weather_df,
        air_quality_df[["timestamp", "pm25", "aqi"]],
        on="timestamp",
        how="inner"
    )

    live_df = live_df.sort_values("timestamp").reset_index(drop=True)

    return live_df


if __name__ == "__main__":

    df = fetch_live_data()
    df.to_csv("data/raw/live_data.csv", index=False)

    print(df.head())
    print(df.tail(10))

    print("\nData shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate timestamps:", df["timestamp"].duplicated().sum())

    print("\nLatest timestamp:", df["timestamp"].max())
    print("Oldest timestamp:", df["timestamp"].min())

    print("\nTime difference distribution:")
    print(df["timestamp"].diff().value_counts())
