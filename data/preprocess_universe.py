import pandas as pd

def preprocess_universe(df):
    """
    Cleans Yahoo Finance data into MultiIndex format.
    Does NOT apply liquidity filtering because Yahoo volume is unreliable.
    """

    # Standardize column names
    df = df.rename(columns={
        "Close": "close",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Volume": "volume"
    })

    # Convert volume to numeric, force errors to NaN
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

    # MultiIndex format
    df = df.set_index(["date", "asset"]).sort_index()

    # Compute next-day returns
    df["ret_1d"] = df.groupby(level=1)["close"].pct_change().shift(-1)

    # Compute VWAP approximation
    df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3

    # Drop rows where essential fields are missing
    df = df.dropna(subset=["close", "open", "high", "low", "ret_1d", "vwap"])

    # DO NOT apply volume filter — Yahoo volume is unreliable
    # If needed later, apply liquidity using pct change or price instead

    print("Final universe shape:", df.shape)
    print("Number of assets:", df.index.get_level_values(1).nunique())

    return df
