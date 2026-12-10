import pandas as pd


#Loading the dataset
def load_data():
    df = pd.read_csv("data/hour.csv")

    #to convert date column to datetime
    df["dteday"] = pd.to_datetime(df["dteday"])

    #to sort observations chronologically
    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)

    df["timestamp"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")

    return df


#Preparing features and target
def prepare_data(df):

    #to create historical demand features
    count_by_time = df.set_index("timestamp")["cnt"]

    df["lag_1"] = (df["timestamp"] - pd.Timedelta(hours=1)).map(count_by_time)
    df["lag_24"] = (df["timestamp"] - pd.Timedelta(hours=24)).map(count_by_time)
    df["lag_168"] = (df["timestamp"] - pd.Timedelta(hours=168)).map(count_by_time)

    #to remove rows without historical values
    df = df.dropna(subset=["lag_1", "lag_24", "lag_168"]).reset_index(drop=True)

    #Linear features
    linear_features = [
        "lag_1",
        "lag_24",
        "lag_168",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "workingday",
        "holiday",
    ]

    #Nonlinear features
    nonlinear_features = linear_features + [
        "hr",
        "weekday",
        "mnth",
        "season",
        "weathersit",
        "yr",
    ]

    #Target (casual and registered are excluded because they add up to cnt)
    target = "cnt"

    #to keep only the columns needed downstream
    columns_to_keep = ["timestamp"] + nonlinear_features + [target]
    df = df[columns_to_keep]

    return df, linear_features, nonlinear_features, target


#Chronological train/test split (no shuffling, to avoid leaking future data)
def split_data(df, test_size=0.2):
    split_index = int(len(df) * (1 - test_size))
    train = df.iloc[:split_index].reset_index(drop=True)
    test = df.iloc[split_index:].reset_index(drop=True)
    return train, test


if __name__ == "__main__":
    df = load_data()
    df, linear_features, nonlinear_features, target = prepare_data(df)

    df.to_csv("data/processed_data.csv", index=False)

    train, test = split_data(df)
    print("Saved data/processed_data.csv")
    print("Total rows:", len(df), "| Train:", len(train), "| Test:", len(test))