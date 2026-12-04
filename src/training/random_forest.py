import pandas as pd
from sklearn.ensemble import RandomForestRegressor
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
        "wind_direction_target"
    ]

    X_train = train_df.drop(columns=["timestamp"] + target_columns)
    y_train = train_df[target_columns]

    X_val = val_df.drop(columns=["timestamp"] + target_columns)
    y_val = val_df[target_columns]

    X_test = test_df.drop(columns=["timestamp"] + target_columns)
    y_test = test_df[target_columns]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    for i, column in enumerate(target_columns):
        actual = y_val[column]
        predicted = y_pred[:, i]

        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = mse ** 0.5
        r2 = r2_score(actual, predicted)

        print(f"\n{column}")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)