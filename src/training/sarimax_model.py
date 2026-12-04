import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


if __name__ == "__main__":

    # Load datasets
    model_df = pd.read_csv("data/processed/model_df.csv")
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")

    # Convert timestamps
    model_df["timestamp"] = pd.to_datetime(model_df["timestamp"], utc=True)
    train_df["timestamp"] = pd.to_datetime(train_df["timestamp"], utc=True)
    val_df["timestamp"] = pd.to_datetime(val_df["timestamp"], utc=True)

    # Set timestamp as index
    model_df = model_df.sort_values("timestamp").set_index("timestamp")

    # Extract AQI training series
    train_start = train_df["timestamp"].min()
    train_end = train_df["timestamp"].max()

    train_aqi = model_df.loc[train_start:train_end, "aqi"]

    # Define and train SARIMAX model
    model = SARIMAX(
        train_aqi,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 1, 24),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model_fit = model.fit(disp=False)

    print("SARIMAX model trained successfully!")

    # Prepare rolling 24-hour-ahead predictions
    predictions = []
    actual_values = []

    for timestamp in val_df["timestamp"]:

        # Forecast 24 hours ahead from the current timestamp
        forecast = model_fit.forecast(steps=24)
        predictions.append(forecast.iloc[-1])

        # Actual AQI at the target timestamp
        target_timestamp = timestamp + pd.Timedelta(hours=24)
        actual = model_df.loc[target_timestamp, "aqi"]
        actual_values.append(actual)

        # Update model with the next actual observation
        next_timestamp = model_fit.data.row_labels[-1] + pd.Timedelta(hours=1)
        while next_timestamp <= timestamp:
            next_actual = model_df.loc[next_timestamp, "aqi"]
            model_fit = model_fit.append(
            pd.Series([next_actual],index=pd.DatetimeIndex([next_timestamp]),name="aqi"),
            refit=False
            )
            next_timestamp += pd.Timedelta(hours=1)

    # Evaluate predictions
    mae = mean_absolute_error(actual_values, predictions)
    rmse = np.sqrt(mean_squared_error(actual_values, predictions))
    r2 = r2_score(actual_values, predictions)

    print("\nSARIMAX AQI Validation Results:")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)