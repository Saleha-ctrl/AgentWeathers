
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if __name__ == "__main__":

    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    target_column = "aqi_target"

    X_train = train_df.drop(columns=[
        "timestamp", "hour", "wind_direction",
        "aqi_target", "temp_target", "precipitation_target",
        "rain_probability_target", "humidity_target",
        "uv_index_target", "wind_speed_target",
        "wind_direction_sin_target", "wind_direction_cos_target"
    ])

    y_train = train_df[target_column]

    X_val = val_df.drop(columns=[
        "timestamp", "hour", "wind_direction",
        "aqi_target", "temp_target", "precipitation_target",
        "rain_probability_target", "humidity_target",
        "uv_index_target", "wind_speed_target",
        "wind_direction_sin_target", "wind_direction_cos_target"
    ])

    y_val = val_df[target_column]

    X_test = test_df.drop(columns=[
        "timestamp", "hour", "wind_direction",
        "aqi_target", "temp_target", "precipitation_target",
        "rain_probability_target", "humidity_target",
        "uv_index_target", "wind_speed_target",
        "wind_direction_sin_target", "wind_direction_cos_target"
    ])

    y_test = test_df[target_column]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_test_pred = model.predict(X_test)

    comparison = pd.DataFrame({
        "Actual_AQI": y_test.values,
        "Predicted_AQI": y_test_pred
    })

    comparison["Error"] = (
        comparison["Actual_AQI"] - comparison["Predicted_AQI"]
    )

    print("\nFirst 20 AQI Predictions:")
    print(comparison.head(20).to_string(index=False))

    print("\nAQI Prediction Summary:")
    print(comparison.describe())

    mae = mean_absolute_error(y_test, y_test_pred)
    rmse = mean_squared_error(y_test, y_test_pred) ** 0.5
    r2 = r2_score(y_test, y_test_pred)

    print("\nFINAL AQI-ONLY RANDOM FOREST TEST RESULTS:")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

    print("\nAQI DISTRIBUTION COMPARISON")

    for name, data in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]:
        print(f"\n{name}:")
        print("Mean:", data.mean())
        print("Std:", data.std())
        print("Min:", data.min())
        print("Max:", data.max())
        print("75th percentile:", data.quantile(0.75))
        print("90th percentile:", data.quantile(0.90))
        print("95th percentile:", data.quantile(0.95))