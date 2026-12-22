
import requests
import pandas as pd


base_url = "https://api.open-meteo.com/v1/forecast"

latitude = 31.5204
longitude = 74.3587


def fetch_live_weather():

    parameters = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "precipitation_probability",
            "uv_index",
            "wind_speed_10m",
            "wind_direction_10m"
        ],
        "past_days": 2,
        "forecast_days": 2,
        "timezone": "UTC"
    }

    response = requests.get(
        base_url,
        params=parameters,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def process_live_weather(data):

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

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    return df


if __name__ == "__main__":

    data = fetch_live_weather()

    df = process_live_weather(data)

    print(df.tail(10))
    print("\nData shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())
