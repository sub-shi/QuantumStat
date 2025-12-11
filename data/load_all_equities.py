import yfinance as yf
import pandas as pd
import time
from .load_all_tickers import get_all_tickers

def load_all_equity_data(batch_size=200, start="2015-01-01", end="2024-12-31"):
    tickers = get_all_tickers()

    all_frames = []
    total = len(tickers)

    for i in range(0, total, batch_size):
        batch = tickers[i:i+batch_size]
        print(f"Fetching batch {i}/{total} ({len(batch)} tickers)")

        try:
            data = yf.download(
                batch,
                start=start,
                end=end,
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True
            )
        except:
            time.sleep(2)
            continue

        for ticker in batch:
            try:
                df = data[ticker].copy()
                df["asset"] = ticker
                df = df.reset_index().rename(columns={"Date": "date"})
                all_frames.append(df)
            except:
                continue

        time.sleep(1)  # Avoid rate limits

    df_all = pd.concat(all_frames, ignore_index=True)
    print("Raw data shape:", df_all.shape)
    return df_all
