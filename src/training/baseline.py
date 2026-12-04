import pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

if __name__ == "__main__":

    test_df = pd.read_csv("data/processed/validation.csv")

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