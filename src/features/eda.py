import pandas as pd
import matplotlib.pyplot as plt

if __name__ == "__main__":

    df = pd.read_csv("data/processed/train.csv")
    model_df = pd.read_csv("data/processed/model_df.csv")

    print("Dataset shape:", df.shape)

    print("\nDataset information:")
    print(df.info())

    print("\nStatistical summary:")
    print(df.describe())

    print("\nMissing values:")
    print(df.isnull().sum())
    
    print("\nHighest AQI readings:")

    print(
        df.nlargest(10, "aqi")[
            ["timestamp", "pm25", "aqi"]
        ].to_string(index=False)
    )

    paqi_df = pd.read_csv("data/raw/paqi_lahore_historical.csv")

    print("\nAQI readings above 300:")
    print(
        df[df["aqi"] > 300][
            ["timestamp", "pm25", "aqi"]
        ].to_string(index=False)
    )

    print("\nNumber of readings above 300:")
    print((df["aqi"] > 300).sum())

    plt.figure(figsize=(15, 5))
    
    plt.plot(df["timestamp"], df["aqi"])

    plt.title("AQI Over Time")
    plt.xlabel("Timestamp")
    plt.ylabel("AQI")

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()