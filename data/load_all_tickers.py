import pandas as pd

def get_all_tickers():
    """
    Loads S&P 500 tickers from a maintained GitHub repository.
    This method avoids Wikipedia and works even behind strict networks.
    """

    print("Fetching S&P 500 symbols from GitHub...")

    url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"

    try:
        df = pd.read_csv(url)
        tickers = df["Symbol"].tolist()

        # Yahoo uses "-" instead of "."
        tickers = [t.replace(".", "-") for t in tickers]

    except Exception as e:
        print("Failed to load S&P500:", e)
        return []

    print(f"Loaded {len(tickers)} tickers.")
    return tickers
