
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


if __name__ == "__main__":

    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    target_columns = [
        "aqi_target",
        "temp_target",
        "precipitation_target",
        "rain_probability_target",
        "humidity_target",
        "uv_index_target",
        "wind_speed_target",
        "wind_direction_sin_target",
        "wind_direction_cos_target"
    ]

    # Separate features and targets
    excluded_columns = ["timestamp", "hour", "wind_direction"] + target_columns

    X_train = train_df.drop(columns=excluded_columns)
    y_train = train_df[target_columns]

    X_val = val_df.drop(columns=excluded_columns)
    y_val = val_df[target_columns]

    X_test = test_df.drop(columns=excluded_columns)
    y_test = test_df[target_columns]

    # Scale features
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Train Ridge Regression
    model = Ridge()
    model.fit(X_train, y_train)

    # Validation predictions
    y_pred = model.predict(X_val)

    print("\n========== VALIDATION RESULTS ==========")

    # Evaluate seven ordinary targets
    for i, column in enumerate(target_columns[:7]):

        actual = y_val[column]
        predicted = y_pred[:, i]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

        print(f"\n{column.upper()} Ridge Regression:")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)

    # Evaluate wind direction
    actual_sin = y_val["wind_direction_sin_target"].to_numpy()
    actual_cos = y_val["wind_direction_cos_target"].to_numpy()

    predicted_sin = y_pred[:, 7]
    predicted_cos = y_pred[:, 8]

    actual_direction = (
        np.degrees(np.arctan2(actual_sin, actual_cos)) + 360
    ) % 360

    predicted_direction = (
        np.degrees(np.arctan2(predicted_sin, predicted_cos)) + 360
    ) % 360

    circular_error = np.abs(
        (predicted_direction - actual_direction + 180) % 360 - 180
    )

    print("\nWIND_DIRECTION Ridge Regression:")
    print("Circular MAE:", circular_error.mean())
    print("Circular RMSE:", np.sqrt(np.mean(circular_error ** 2)))

    # Validation baseline comparison
    print("\n========== VALIDATION BASELINE ==========")

    for column in target_columns[:7]:

        actual = val_df[column]
        predicted = val_df[column.replace("_target", "")]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

        print(f"\n{column.upper()} Baseline:")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)

    # Wind direction baseline
    actual_sin = val_df["wind_direction_sin_target"].to_numpy()
    actual_cos = val_df["wind_direction_cos_target"].to_numpy()

    predicted_sin = val_df["wind_direction_sin"].to_numpy()
    predicted_cos = val_df["wind_direction_cos"].to_numpy()

    actual_direction = (
        np.degrees(np.arctan2(actual_sin, actual_cos)) + 360
    ) % 360

    predicted_direction = (
        np.degrees(np.arctan2(predicted_sin, predicted_cos)) + 360
    ) % 360

    circular_error = np.abs(
        (predicted_direction - actual_direction + 180) % 360 - 180
    )

    print("\nWIND_DIRECTION Baseline:")
    print("Circular MAE:", circular_error.mean())
    print("Circular RMSE:", np.sqrt(np.mean(circular_error ** 2)))

    # Final test evaluation
    y_test_pred = model.predict(X_test)

    print("\n========== FINAL TEST RESULTS ==========")

    for i, column in enumerate(target_columns[:7]):

        actual = y_test[column]
        predicted = y_test_pred[:, i]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

        print(f"\n{column.upper()} Ridge Regression:")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)

    # Test wind direction
    actual_sin = y_test["wind_direction_sin_target"].to_numpy()
    actual_cos = y_test["wind_direction_cos_target"].to_numpy()

    predicted_sin = y_test_pred[:, 7]
    predicted_cos = y_test_pred[:, 8]

    actual_direction = (
        np.degrees(np.arctan2(actual_sin, actual_cos)) + 360
    ) % 360

    predicted_direction = (
        np.degrees(np.arctan2(predicted_sin, predicted_cos)) + 360
    ) % 360

    circular_error = np.abs(
        (predicted_direction - actual_direction + 180) % 360 - 180
    )

    print("\nWIND_DIRECTION Ridge Regression:")
    print("Circular MAE:", circular_error.mean())
    print("Circular RMSE:", np.sqrt(np.mean(circular_error ** 2)))
