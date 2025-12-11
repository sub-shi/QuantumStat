import yfinance as yf
import pandas as pd

def load_market_data():
    tickers = ["AAPL", "MSFT", "AMZN", "GOOG", "META", "TSLA", "NFLX"]

    data_raw = yf.download(
        tickers,
        start="2018-01-01",
        end="2023-12-31",
        group_by="ticker",
        auto_adjust=True
    )

    frames = []
    for ticker in tickers:
        df = data_raw[ticker].copy()
        df["asset"] = ticker
        df = df.reset_index().rename(columns={"Date": "date"})
        frames.append(df)

    df = pd.concat(frames)
    df = df.set_index(["date", "asset"]).sort_index()

    df = df[["Close", "Open", "High", "Low", "Volume"]].rename(columns={
        "Close": "close"
    })

    df["ret_1d"] = df.groupby(level=1)["close"].pct_change().shift(-1)
    df["vwap"] = (df["High"] + df["Low"] + df["close"]) / 3

    print("Loaded market data:")
    print(df.head())

    return df

if __name__ == "__main__":
    df = load_market_data()
    df.to_parquet("market_data.parquet")
    print("\nSaved to market_data.parquet")
