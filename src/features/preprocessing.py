
import numpy as np
import pandas as pd


if __name__ == "__main__":

    # Load datasets
    weather_df = pd.read_csv("data/raw/historical_weather.csv")
    forecast_features_df = pd.read_csv("data/raw/historical_forecast_features.csv")
    air_quality_df = pd.read_csv("data/raw/paqi_lahore_historical.csv")

    # Convert timestamps to UTC
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"], utc=True)
    forecast_features_df["timestamp"] = pd.to_datetime(forecast_features_df["timestamp"], utc=True)
    air_quality_df["timestamp"] = pd.to_datetime(air_quality_df["timestamp"], utc=True)

    # Remove duplicate weather measurements from other sources
    weather_df = weather_df.drop(columns=["rain_probability", "uv_index"])
    air_quality_df = air_quality_df.drop(columns=["temperature", "humidity"])

    # Merge datasets
    final_df = pd.merge(
        pd.merge(weather_df, forecast_features_df, on="timestamp", how="left"),
        air_quality_df,
        on="timestamp",
        how="left"
    )

    # Check missing values
    print("Dataset shape:", final_df.shape)
    print("\nMissing values:")
    print(final_df.isnull().sum())

    print("\nMissing AQI records:")
    missing_paqi = final_df[final_df["aqi"].isnull()]
    print(missing_paqi[["timestamp", "pm25", "aqi"]].to_string(index=False))

    # Keep records with valid AQI and PM2.5
    model_df = final_df.dropna(subset=["aqi", "pm25"]).copy()

    # Sort records chronologically
    model_df = model_df.sort_values("timestamp").reset_index(drop=True)

    # Extract time-based features
    model_df["hour"] = model_df["timestamp"].dt.hour
    model_df["day"] = model_df["timestamp"].dt.day
    model_df["month"] = model_df["timestamp"].dt.month
    model_df["day_of_week"] = model_df["timestamp"].dt.day_of_week

    # Encode hours
    model_df["hour_sin"] = np.sin(2 * np.pi * model_df["hour"] / 24)
    model_df["hour_cos"] = np.cos(2 * np.pi * model_df["hour"] / 24)

    # Encode wind direction
    model_df["wind_direction_sin"] = np.sin(
        2 * np.pi * model_df["wind_direction"] / 360
    )
    model_df["wind_direction_cos"] = np.cos(
        2 * np.pi * model_df["wind_direction"] / 360
    )

    # Calculate 3-hour rolling averages
    rolling_columns = [
        "aqi",
        "pm25",
        "temp",
        "humidity",
        "precipitation",
        "wind_speed"
    ]

    for column in rolling_columns:
        model_df[f"{column}_rolling_avg_3h"] = (
            model_df[column].rolling(window=3).mean()
        )

    # Calculate hourly rate of change
    change_columns = [
        "aqi",
        "pm25",
        "temp",
        "humidity",
        "precipitation",
        "wind_speed"
    ]

    for column in change_columns:
        model_df[f"{column}_change"] = model_df[column].diff()

    # Create lag features
    lag_columns = [
        "aqi",
        "pm25",
        "temp",
        "humidity",
        "wind_speed",
        "wind_direction_sin",
        "wind_direction_cos"
    ]

    for column in lag_columns:
        for lag in [1, 3, 24]:
            model_df[f"{column}_lag_{lag}h"] = model_df[column].shift(lag)

    # Create targets 24 hours ahead
    target_columns = [
        "aqi",
        "temp",
        "precipitation",
        "rain_probability",
        "humidity",
        "uv_index",
        "wind_speed",
        "wind_direction"
    ]

    for column in target_columns:
        model_df[f"{column}_target"] = model_df[column].shift(-24)

    # Remove rows with missing features or future targets
    model_df = model_df.dropna().copy()

    print("\nModel dataset shape:", model_df.shape)
    print("\nMissing values:")
    print(model_df.isnull().sum())

    # Chronological train-validation-test split
    total_rows = len(model_df)

    train_size = int(total_rows * 0.70)
    val_size = int(total_rows * 0.15)

    train_df = model_df.iloc[:train_size].copy()

    val_start = train_size + 24
    val_end = val_start + val_size

    val_df = model_df.iloc[val_start:val_end].copy()

    test_start = val_end + 24

    test_df = model_df.iloc[test_start:test_start + (total_rows - train_size - val_size)].copy()

    print("\nTraining rows:", len(train_df))
    print("Validation rows:", len(val_df))
    print("Testing rows:", len(test_df))

    print(model_df[[
        "timestamp",
        "hour",
        "day",
        "month",
        "day_of_week",
        "temp_rolling_avg_3h",
        "temp_change"
    ]].head())

    # Separate input features and target columns
    target_columns = [
        "aqi_target",
        "temp_target",
        "precipitation_target",
        "rain_probability_target",
        "humidity_target",
        "uv_index_target",
        "wind_speed_target",
        "wind_direction_target"
    ]

    X_train = train_df.drop(columns=["timestamp", "hour", "wind_direction"] + target_columns)
    y_train = train_df[target_columns]

    X_val = val_df.drop(columns=["timestamp", "hour", "wind_direction"] + target_columns)
    y_val = val_df[target_columns]

    X_test = test_df.drop(columns=["timestamp", "hour", "wind_direction"] + target_columns)
    y_test = test_df[target_columns]

    print("Training features:", X_train.shape)
    print("Training targets:", y_train.shape)

    print("Validation features:", X_val.shape)
    print("Validation targets:", y_val.shape)

    print("Testing features:", X_test.shape)
    print("Testing targets:", y_test.shape)

    # Save processed datasets
    train_df.to_csv("data/processed/train.csv", index=False)
    val_df.to_csv("data/processed/validation.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)
    model_df.to_csv("data/processed/model_df.csv", index=False)

    print("\nProcessed datasets saved successfully.")
