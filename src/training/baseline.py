import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if __name__ == "__main__":
    test_df = pd.read_csv("data/processed/test.csv")
    targets = ["temp","precipitation","rain_probability","humidity","uv_index","wind_speed"]
    if test_df.empty:
        raise SystemExit("Test dataset is empty. Run python -m src.features.preprocessing first.")
    for c in targets:
        actual = test_df[f"{c}_target"]
        pred = test_df[c]
        print(f"\n{c.upper()} persistence baseline")
        print("MAE:", mean_absolute_error(actual,pred))
        print("RMSE:", np.sqrt(mean_squared_error(actual,pred)))
        print("R2:", r2_score(actual,pred))
    a_sin,a_cos = test_df.wind_direction_sin_target,test_df.wind_direction_cos_target
    p_sin,p_cos = test_df.wind_direction_sin,test_df.wind_direction_cos
    a=(np.degrees(np.arctan2(a_sin,a_cos))+360)%360
    p=(np.degrees(np.arctan2(p_sin,p_cos))+360)%360
    err=np.abs((p-a+180)%360-180)
    print("\nWind direction circular MAE:",err.mean())
    print("Wind direction circular RMSE:",np.sqrt(np.mean(err**2)))
