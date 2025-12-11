from data.load_all_equities import load_all_equity_data
from data.preprocess_universe import preprocess_universe

print("Downloading all equities...")
df_raw = load_all_equity_data()

print("Preprocessing...")
df = preprocess_universe(df_raw)

df.to_parquet("data/universe.parquet")
print("Saved: data/universe.parquet")
