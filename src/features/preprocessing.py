
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def create_features(df):
    df = df.copy()

    # Sort records chronologically
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Check duplicate timestamps
    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    # Check continuous hourly timestamps
    if not (
        df["timestamp"].diff().dropna()
        == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Weather data must have continuous hourly timestamps."
        )

    # Extract time-based features
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week

    # Encode hours
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Encode wind direction
    df["wind_direction_sin"] = np.sin(
        2 * np.pi * df["wind_direction"] / 360
    )

    df["wind_direction_cos"] = np.cos(
        2 * np.pi * df["wind_direction"] / 360
    )

    # Calculate rolling statistics
    rolling_columns = [
        "temp",
        "humidity",
        "precipitation",
        "wind_speed"
    ]

    for column in rolling_columns:
        df[f"{column}_rolling_avg_3h"] = (
            df[column].rolling(window=3).mean()
        )

        df[f"{column}_rolling_avg_6h"] = (
            df[column].rolling(window=6).mean()
        )

        df[f"{column}_rolling_avg_24h"] = (
            df[column].rolling(window=24).mean()
        )

        df[f"{column}_rolling_std_24h"] = (
            df[column].rolling(window=24).std()
        )

        # Calculate hourly rate of change
        df[f"{column}_change"] = df[column].diff()

    # Create lag features
    lag_columns = [
        "temp",
        "humidity",
        "wind_speed",
        "precipitation",
        "wind_direction_sin",
        "wind_direction_cos",
        "uv_index",
        "rain_probability"
    ]

    for column in lag_columns:
        for lag in [1, 3, 24]:
            df[f"{column}_lag_{lag}h"] = (
                df[column].shift(lag)
            )

    return df


def create_targets(df):
    df = df.copy()

    # Create targets 24 hours ahead
    target_columns = [
        "temp",
        "precipitation",
        "rain_probability",
        "humidity",
        "uv_index",
        "wind_speed",
        "wind_direction_sin",
        "wind_direction_cos"
    ]

    for column in target_columns:
        df[f"{column}_target"] = (
            df[column].shift(-24)
        )

    return df


def main():
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load historical datasets
    weather_path = RAW_DIR / "historical_weather.csv"
    forecast_path = RAW_DIR / "historical_forecast_features.csv"

    if not weather_path.exists():
        raise FileNotFoundError(weather_path)

    if not forecast_path.exists():
        raise FileNotFoundError(forecast_path)

    weather_df = pd.read_csv(weather_path)
    forecast_df = pd.read_csv(forecast_path)

    # Convert timestamps to UTC
    weather_df["timestamp"] = pd.to_datetime(
        weather_df["timestamp"], utc=True
    )

    forecast_df["timestamp"] = pd.to_datetime(
        forecast_df["timestamp"], utc=True
    )

    # Check duplicate timestamps
    if weather_df["timestamp"].duplicated().any():
        raise ValueError(
            "Duplicate weather timestamps found."
        )

    if forecast_df["timestamp"].duplicated().any():
        raise ValueError(
            "Duplicate forecast-feature timestamps found."
        )

    # Remove duplicate weather measurements
    weather_df = weather_df.drop(
        columns=["rain_probability", "uv_index"],
        errors="ignore"
    )

    # Merge weather and forecast features
    df = weather_df.merge(
        forecast_df[
            ["timestamp", "rain_probability", "uv_index"]
        ],
        on="timestamp",
        how="left",
        validate="one_to_one"
    )

    # Required weather columns
    required = [
        "temp",
        "humidity",
        "precipitation",
        "wind_speed",
        "wind_direction",
        "rain_probability",
        "uv_index"
    ]

    missing_columns = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Check missing values
    print("Dataset shape after merging:", df.shape)

    print("\nMissing values before preprocessing:")
    print(df[required].isnull().sum())

    # Remove records with missing required weather values
    df = df.dropna(
        subset=required
    ).copy()

    if len(df) < 100:
        raise ValueError(
            f"Not enough complete weather records: {len(df)}"
        )

    # Check timestamps after removing missing records
    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if not (
        df["timestamp"].diff().dropna()
        == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Missing hourly records detected after merging. "
            "Cannot create reliable 24-hour targets."
        )

    # Check numerical values
    df[required] = df[required].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if df[required].isnull().any().any():
        raise ValueError(
            "Non-numeric or missing weather values found."
        )

    if not np.isfinite(df[required].to_numpy()).all():
        raise ValueError(
            "Infinite weather values found."
        )

    # Create features
    df = create_features(df)

    # Create future targets
    df = create_targets(df)

    # Remove rows with missing features or future targets
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna().reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "Weather model dataset is empty."
        )

    # Separate input features and targets
    target_columns = [
        "temp_target",
        "precipitation_target",
        "rain_probability_target",
        "humidity_target",
        "uv_index_target",
        "wind_speed_target",
        "wind_direction_sin_target",
        "wind_direction_cos_target"
    ]

    feature_columns = [
        column
        for column in df.columns
        if column not in (
            ["timestamp", "wind_direction"]
            + target_columns
        )
    ]

    # Check feature and target columns
    X = df[feature_columns]
    y = df[target_columns]

    if X.empty or y.empty:
        raise ValueError(
            "Feature or target dataset is empty."
        )

    # Check chronological order
    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError(
            "Dataset is not chronologically ordered."
        )

    # Chronological train-validation-test split
    total = len(df)

    train_size = int(total * 0.70)
    val_size = int(total * 0.15)

    # Training data
    train_df = df.iloc[:train_size].copy()

    # Validation data with a 24-hour gap
    val_start = train_size + 24
    val_end = val_start + val_size

    val_df = df.iloc[val_start:val_end].copy()

    # Testing data with another 24-hour gap
    test_start = val_end + 24

    test_df = df.iloc[test_start:].copy()

    # Check that all splits contain records
    for name, split in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df)
    ]:
        if split.empty:
            raise ValueError(
                f"{name} dataset is empty."
            )

    # Separate input features and targets for each split
    X_train = train_df[feature_columns]
    y_train = train_df[target_columns]

    X_val = val_df[feature_columns]
    y_val = val_df[target_columns]

    X_test = test_df[feature_columns]
    y_test = test_df[target_columns]

    # Display dataset information
    print("\nWeather preprocessing completed.")

    print("\nFull dataset:", df.shape)

    print("\nTraining:", train_df.shape)
    print("Validation:", val_df.shape)
    print("Testing:", test_df.shape)

    print("\nTraining features:", X_train.shape)
    print("Training targets:", y_train.shape)

    print("\nValidation features:", X_val.shape)
    print("Validation targets:", y_val.shape)

    print("\nTesting features:", X_test.shape)
    print("Testing targets:", y_test.shape)

    print("\nFeature count:", len(feature_columns))
    print("Target count:", len(target_columns))

    # Save processed datasets
    train_df.to_csv(
        PROCESSED_DIR / "train.csv",
        index=False
    )

    val_df.to_csv(
        PROCESSED_DIR / "validation.csv",
        index=False
    )

    test_df.to_csv(
        PROCESSED_DIR / "test.csv",
        index=False
    )

    df.to_csv(
        PROCESSED_DIR / "model_df.csv",
        index=False
    )

    # Save feature and target names
    pd.Series(
        feature_columns,
        name="feature"
    ).to_csv(
        PROCESSED_DIR / "feature_columns.csv",
        index=False
    )

    pd.Series(
        target_columns,
        name="target"
    ).to_csv(
        PROCESSED_DIR / "target_columns.csv",
        index=False
    )

    print(
        "\nProcessed datasets saved successfully."
    )


if __name__ == "__main__":
    main()
