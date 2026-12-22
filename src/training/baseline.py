import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

if __name__ == "__main__":

    test_df = pd.read_csv("data/processed/test.csv")

    target_columns = [
        "aqi",
        "temp",
        "precipitation",
        "rain_probability",
        "humidity",
        "uv_index",
        "wind_speed",
    ]

    for column in target_columns:
        test_df[f"{column}_baseline"] = test_df[column]

    for column in target_columns:
        actual = test_df[f"{column}_target"]
        predicted = test_df[f"{column}_baseline"]

        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = mse ** 0.5
        r2 = r2_score(actual, predicted)

        print(f"\n{column.upper()} Baseline:")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)

    actual_sin = test_df["wind_direction_sin_target"]
    actual_cos = test_df["wind_direction_cos_target"]

    predicted_sin = test_df["wind_direction_sin"]
    predicted_cos = test_df["wind_direction_cos"]

    actual_direction = (
        np.degrees(np.arctan2(actual_sin, actual_cos)) + 360) % 360

    predicted_direction = (
        np.degrees(np.arctan2(predicted_sin, predicted_cos)) + 360) % 360

    circular_error = np.abs(
        (predicted_direction - actual_direction + 180) % 360 - 180)

    print("\nWIND_DIRECTION Baseline:")
    print("Circular MAE:", circular_error.mean())
    print("Circular RMSE:", np.sqrt(np.mean(circular_error ** 2)))