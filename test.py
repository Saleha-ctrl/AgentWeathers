import pandas as pd

weather = pd.read_csv("data/raw/historical_weather.csv")
forecast = pd.read_csv("data/raw/historical_forecast_features.csv")
aqi = pd.read_csv("data/raw/paqi_lahore_historical.csv")

for df in [weather, forecast, aqi]:
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

print("Weather rows:", len(weather))
print("Forecast feature rows:", len(forecast))
print("PAQI rows:", len(aqi))

print("\nWeather and PAQI exact timestamp matches:",
      len(set(weather["timestamp"]) & set(aqi["timestamp"])))

print("Forecast and PAQI exact timestamp matches:",
      len(set(forecast["timestamp"]) & set(aqi["timestamp"])))

print("\nPAQI timestamps:")
print(aqi["timestamp"].head(5).to_list())