
import requests
import pandas as pd

base_url = "https://hawanama-152782825429.asia-south1.run.app/api/v1/cities/lahore/historical"

def fetch_historical_data():

    parameters = {
        "hours": 4320
    }

    response = requests.get(
        base_url,
        params=parameters,
        timeout=30
    )

    response.raise_for_status()
    return response.json()


if __name__ == "__main__":

    data = fetch_historical_data()
    readings = data["readings"]

    air_quality_records = []

    for reading in readings:

        timestamp = reading["timestamp"]
        pm25 = reading["avg_pm25"]
        aqi = reading["avg_aqi"]
        temp = reading["avg_temp"]
        humidity = reading["avg_humidity"]

        air_quality = {
            "timestamp": timestamp,
            "pm25": pm25,
            "aqi": aqi,
            "temperature": temp,
            "humidity": humidity
        }

        air_quality_records.append(air_quality)

    df = pd.DataFrame(air_quality_records)

    print(df.head())

    df.to_csv("data/raw/paqi_lahore_historical.csv", index=False)