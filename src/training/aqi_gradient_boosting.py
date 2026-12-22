
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if __name__ == "__main__":

    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    target_column = "aqi_target"

    columns_to_drop = [
        "timestamp", "hour", "wind_direction",
        "aqi_target", "temp_target", "precipitation_target",
        "rain_probability_target", "humidity_target",
        "uv_index_target", "wind_speed_target",
        "wind_direction_sin_target", "wind_direction_cos_target"
    ]

    X_train = train_df.drop(columns=columns_to_drop)
    y_train = train_df[target_column]

    X_test = test_df.drop(columns=columns_to_drop)
    y_test = test_df[target_column]

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=2,
        min_samples_leaf=2,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_test_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_test_pred)
    rmse = mean_squared_error(y_test, y_test_pred) ** 0.5
    r2 = r2_score(y_test, y_test_pred)

    print("\nGRADIENT BOOSTING TEST RESULTS:")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")
