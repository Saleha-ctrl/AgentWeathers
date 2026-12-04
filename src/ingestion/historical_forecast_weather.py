import requests
import pandas as pd

base_url = "https://historical-forecast-api.open-meteo.com/v1/forecast"

latitude = 31.5204
longitude = 74.3587

def fetch_historical_forecast():
    parameters = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": "2026-05-26",
        "end_date": "2026-11-22",
        "hourly": [
            "precipitation_probability",
            "uv_index"
        ],
        "timezone": "UTC"
    }

    response = requests.get(base_url, params=parameters, timeout=30)
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    data = fetch_historical_forecast()
    hourly = data["hourly"]

    weather_records = []

    for i in range(len(hourly["time"])):
        weather = {
            "timestamp": hourly["time"][i],
            "rain_probability": hourly["precipitation_probability"][i],
            "uv_index": hourly["uv_index"][i]
        }

        weather_records.append(weather)

    df = pd.DataFrame(weather_records)

    print(df.head())
    print(df.shape)
    print(df.isnull().sum())

    df.to_csv("../../data/raw/historical_forecast_features.csv", index=False)