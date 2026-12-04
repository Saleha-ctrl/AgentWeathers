import pandas as pd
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
        "wind_direction_target"
    ]

    X_train = train_df.drop(columns=["timestamp"] + target_columns)
    y_train = train_df[target_columns]

    X_val = val_df.drop(columns=["timestamp"] + target_columns)
    y_val = val_df[target_columns]

    X_test = test_df.drop(columns=["timestamp"] + target_columns)
    y_test = test_df[target_columns]

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    model = Ridge()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)   

    for i, column in enumerate(target_columns):
        actual = y_val[column]
        predicted = y_pred[:, i]

        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = mse ** 0.5
        r2 = r2_score(actual, predicted)

        print(f"\n{column.upper()} Ridge Regression:")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)
    
        
    for column in target_columns:
        actual = val_df[column]
        predicted = val_df[column.replace("_target", "")]

        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = mse ** 0.5
        r2 = r2_score(actual, predicted)

        print(f"\n{column.upper()} Baseline:")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)