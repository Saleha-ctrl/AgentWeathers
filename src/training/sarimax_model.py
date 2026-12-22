import pandas as pd
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def rolling_forecast(model_fit, eval_df, model_df, target):

    predictions = []
    actual_values = []

    for _, row in eval_df.iterrows():
        timestamp = row["timestamp"]

        # Update model with actual observations up to current timestamp
        next_timestamp = model_fit.data.row_labels[-1] + pd.Timedelta(hours=1)

        while next_timestamp <= timestamp:

            next_actual = model_df.loc[next_timestamp, target]

            new_observation = pd.Series(
                [next_actual],
                index=pd.DatetimeIndex([next_timestamp]),
                name=target
            )

            # Update model without retraining
            model_fit = model_fit.extend(new_observation)

            next_timestamp += pd.Timedelta(hours=1)

        # Actual target after 24 hours
        actual = row[f"{target}_target"]

        # Skip missing actual values
        if pd.isna(actual):
            continue

        # Forecast the next 24 hours
        forecast = model_fit.forecast(steps=24)

        predictions.append(forecast.iloc[-1])
        actual_values.append(actual)

    return model_fit, predictions, actual_values


def evaluate_model(actual_values, predictions, dataset_name, target):

    if len(actual_values) == 0:
        print(f"No valid predictions available for {dataset_name}.")
        return

    mae = mean_absolute_error(actual_values, predictions)
    rmse = np.sqrt(mean_squared_error(actual_values, predictions))
    r2 = r2_score(actual_values, predictions)

    print(f"\nSARIMAX {target.upper()} {dataset_name} Results:")
    print("Evaluated predictions:", len(actual_values))
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)


def evaluate_wind_direction(actual_sin, actual_cos, predicted_sin, predicted_cos, dataset_name):

    actual_direction = (
        np.degrees(np.arctan2(actual_sin, actual_cos)) + 360
    ) % 360

    predicted_direction = (
        np.degrees(np.arctan2(predicted_sin, predicted_cos)) + 360
    ) % 360

    circular_error = np.abs(
        (predicted_direction - actual_direction + 180) % 360 - 180
    )

    print(f"\nSARIMAX WIND_DIRECTION {dataset_name} Results:")
    print("Evaluated predictions:", len(circular_error))
    print("Circular MAE:", circular_error.mean())
    print("Circular RMSE:", np.sqrt(np.mean(circular_error ** 2)))


if __name__ == "__main__":

    # Load datasets
    model_df = pd.read_csv("data/processed/model_df.csv")
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    # Convert timestamps to UTC
    model_df["timestamp"] = pd.to_datetime(
        model_df["timestamp"], utc=True
    )
    train_df["timestamp"] = pd.to_datetime(
        train_df["timestamp"], utc=True
    )
    val_df["timestamp"] = pd.to_datetime(
        val_df["timestamp"], utc=True
    )
    test_df["timestamp"] = pd.to_datetime(
        test_df["timestamp"], utc=True
    )

    # Sort and set timestamp as index
    model_df = model_df.sort_values("timestamp").set_index("timestamp")

    # Ensure chronological evaluation
    val_df = val_df.sort_values("timestamp").reset_index(drop=True)
    test_df = test_df.sort_values("timestamp").reset_index(drop=True)

    # Define targets
    target_columns = [
        "aqi",
        "temp",
        "precipitation",
        "rain_probability",
        "humidity",
        "uv_index",
        "wind_speed",
        "wind_direction_sin",
        "wind_direction_cos"
    ]

    # Extract training timestamps
    train_start = train_df["timestamp"].min()
    train_end = train_df["timestamp"].max()

    for target in target_columns:

        print(f"\n========== TRAINING SARIMAX FOR {target.upper()} ==========")

        train_target = model_df.loc[train_start:train_end, target]

        # Define SARIMAX model
        model = SARIMAX(
            train_target,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 24),
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        # Train model
        model_fit = model.fit(disp=False)

        print("SARIMAX model trained successfully!")

        # Validation evaluation
        model_fit, val_predictions, val_actual_values = rolling_forecast(
            model_fit, val_df, model_df, target
        )

        # Test evaluation
        model_fit, test_predictions, test_actual_values = rolling_forecast(
            model_fit, test_df, model_df, target
        )

        # Store wind direction results
        if target == "wind_direction_sin":
            val_wind_sin = (val_actual_values, val_predictions)
            test_wind_sin = (test_actual_values, test_predictions)

        elif target == "wind_direction_cos":
            val_wind_cos = (val_actual_values, val_predictions)
            test_wind_cos = (test_actual_values, test_predictions)

        else:
            evaluate_model(
                val_actual_values,
                val_predictions,
                "Validation",
                target
            )

            evaluate_model(
                test_actual_values,
                test_predictions,
                "Test",
                target
            )

    # Evaluate wind direction using circular metrics
    evaluate_wind_direction(
        val_wind_sin[0],
        val_wind_cos[0],
        val_wind_sin[1],
        val_wind_cos[1],
        "Validation"
    )

    evaluate_wind_direction(
        test_wind_sin[0],
        test_wind_cos[0],
        test_wind_sin[1],
        test_wind_cos[1],
        "Test"
    )
