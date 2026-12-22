
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


if __name__ == "__main__":

    # Load datasets
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    target_column = "aqi_target"

    columns_to_drop = [
        "timestamp",
        "hour",
        "wind_direction",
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

    # Combine training and validation data after selecting
    # the configuration using validation results
    train_val_df = pd.concat(
        [train_df, val_df],
        ignore_index=True
    )

    X_train = train_val_df.drop(columns=columns_to_drop)
    y_train = train_val_df[target_column]

    X_test = test_df.drop(columns=columns_to_drop)
    y_test = test_df[target_column]

    # Selected configuration
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=2,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    # Train model
    model.fit(X_train, y_train)

    # Save trained model
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/aqi_xgboost.joblib")

    print("\nAQI XGBoost model saved successfully.")

    # XGBoost predictions
    y_pred = model.predict(X_test)

    # Persistence baseline: predict current AQI as the AQI 24 hours ahead
    baseline_pred = X_test["aqi"]

    # Evaluate XGBoost
    xgb_mae = mean_absolute_error(y_test, y_pred)
    xgb_rmse = mean_squared_error(y_test, y_pred) ** 0.5
    xgb_r2 = r2_score(y_test, y_pred)

    # Evaluate persistence baseline
    baseline_mae = mean_absolute_error(y_test, baseline_pred)
    baseline_rmse = mean_squared_error(y_test, baseline_pred) ** 0.5
    baseline_r2 = r2_score(y_test, baseline_pred)

    # Display results
    results = pd.DataFrame([
        {
            "Model": "Persistence Baseline",
            "MAE": baseline_mae,
            "RMSE": baseline_rmse,
            "R2": baseline_r2
        },
        {
            "Model": "XGBoost",
            "MAE": xgb_mae,
            "RMSE": xgb_rmse,
            "R2": xgb_r2
        }
    ])

    print("\nAQI TEST RESULTS:")
    print(results.to_string(index=False))

    # Prediction comparison
    print("\nPREDICTION STATISTICS:")
    print(f"Actual AQI mean:      {y_test.mean():.2f}")
    print(f"Predicted AQI mean:   {y_pred.mean():.2f}")
    print(f"Actual AQI std:       {y_test.std():.2f}")
    print(f"Predicted AQI std:    {pd.Series(y_pred).std():.2f}")
    print(f"Actual AQI maximum:   {y_test.max():.2f}")
    print(f"Predicted AQI maximum:{y_pred.max():.2f}")


    # Feature importance
    feature_importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": model.feature_importances_
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nTOP 20 IMPORTANT FEATURES:")
    print(feature_importance.head(20).to_string(index=False))
