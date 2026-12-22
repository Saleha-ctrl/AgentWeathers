
import os
import joblib
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


if __name__ == "__main__":

    # Load historical model data
    model_df = pd.read_csv("data/processed/model_df.csv")

    model_df["timestamp"] = pd.to_datetime(
        model_df["timestamp"], utc=True
    )

    model_df = (
        model_df.sort_values("timestamp")
        .set_index("timestamp")
    )

    # Load training and validation datasets
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")

    train_df["timestamp"] = pd.to_datetime(
        train_df["timestamp"], utc=True
    )

    val_df["timestamp"] = pd.to_datetime(
        val_df["timestamp"], utc=True
    )

    # Use all historical observations available up to validation end.
    # This preserves the continuous hourly series for SARIMAX.
    train_start = train_df["timestamp"].min()
    val_end = val_df["timestamp"].max()

    final_training_data = model_df.loc[
        train_start:val_end
    ]

    # Selected SARIMAX configurations
    configurations = {
        "humidity": {
            "order": (1, 0, 1),
            "seasonal_order": (1, 0, 1, 24)
        },
        "wind_speed": {
            "order": (2, 0, 2),
            "seasonal_order": (1, 0, 1, 24)
        }
    }

    # Create models directory
    os.makedirs("models", exist_ok=True)

    for target, config in configurations.items():

        print(f"\nTraining final SARIMAX model for {target}...")

        target_data = final_training_data[target]

        model = SARIMAX(
            target_data,
            order=config["order"],
            seasonal_order=config["seasonal_order"],
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        model_fit = model.fit(disp=False)

        # Save fitted model before any test-period updates
        model_path = f"models/sarimax_{target}.joblib"

        joblib.dump(model_fit, model_path)

        print(f"{target} model saved successfully.")
        print(f"Training observations: {len(target_data)}")
        print(f"Saved to: {model_path}")

    print("\nAll selected SARIMAX models saved successfully!")
