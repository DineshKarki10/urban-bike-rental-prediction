import pandas as pd
import numpy as np
from pathlib import Path


#Target variable
TARGET = "cnt"


#Features used by both models
FEATURES = [
    "lag_1",
    "lag_24",
    "temp",
    "hum",
    "windspeed",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "holiday",
    "workingday",
    "weather"
]


def load_and_prepare(path):

    #Load original dataset
    df = pd.read_csv(path)

    #Check required columns
    required = [
        "dteday", "hr", "cnt", "temp", "hum",
        "windspeed", "weekday", "holiday",
        "workingday", "weathersit"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    #Combine date and hour
    df["datetime"] = (
        pd.to_datetime(df["dteday"]) +
        pd.to_timedelta(df["hr"], unit="h")
    )

    #Sort chronologically
    df = df.sort_values("datetime")

    #Remove duplicate timestamps
    df = df.drop_duplicates(
        subset="datetime"
    ).reset_index(drop=True)

    #Cyclical encoding of hour
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hr"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hr"] / 24
    )

    #Cyclical encoding of weekday
    df["weekday_sin"] = np.sin(
        2 * np.pi * df["weekday"] / 7
    )

    df["weekday_cos"] = np.cos(
        2 * np.pi * df["weekday"] / 7
    )

    #Time-series lag features
    #Previous hour's rental count
    df["lag_1"] = df["cnt"].shift(1)

    #Rental count 24 hours earlier
    df["lag_24"] = df["cnt"].shift(24)

    #Weather feature
    df["weather"] = df["weathersit"]

    #Remove rows with missing lag values
    df = df.dropna(
        subset=FEATURES + [TARGET]
    ).reset_index(drop=True)

    #Remove unexpected infinite values
    df[FEATURES + [TARGET]] = (
        df[FEATURES + [TARGET]]
        .replace([np.inf, -np.inf], np.nan)
    )

    df = df.dropna(
        subset=FEATURES + [TARGET]
    ).reset_index(drop=True)

    return df


def chronological_split(df, train_fraction=0.80):

    #Do not shuffle time-series observations
    if not 0.5 <= train_fraction < 1:
        raise ValueError("Invalid train fraction.")

    split_index = int(
        len(df) * train_fraction
    )

    train = df.iloc[:split_index].copy()

    test = df.iloc[split_index:].copy()

    return train, test


def save_cleaned_data(df, path):

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(path, index=False)