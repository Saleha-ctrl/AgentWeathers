import requests
import pandas as pd

base_url = "https://archive-api.open-meteo.com/v1/archive"

latitude = 31.5204
longitude = 74.3587

def fetch_historical_weather():
    parameters = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": "2026-05-26",
        "end_date": "2026-11-22",
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "precipitation_probability",
            "uv_index",
            "wind_speed_10m",
            "wind_direction_10m"
        ],
        "timezone": "UTC"
    }

    response = requests.get(base_url, params=parameters, timeout=30)
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    data = fetch_historical_weather()

    hourly = data["hourly"]
    weather_records = []

    for i in range(len(hourly["time"])):
        weather = {
            "timestamp": hourly["time"][i],
            "temp": hourly["temperature_2m"][i],
            "humidity": hourly["relative_humidity_2m"][i],
            "precipitation": hourly["precipitation"][i],
            "rain_probability": hourly["precipitation_probability"][i],
            "uv_index": hourly["uv_index"][i],
            "wind_speed": hourly["wind_speed_10m"][i],
            "wind_direction": hourly["wind_direction_10m"][i]
        }

        weather_records.append(weather)

    df = pd.DataFrame(weather_records)

    print(df.head())
    print(df.shape)

    df.to_csv("../../data/raw/historical_weather.csv", index=False)