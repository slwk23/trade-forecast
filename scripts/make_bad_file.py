"""Second incident: a corrupted delivery (one month missing, one negative value)."""

import pandas as pd

df = pd.read_csv("data/processed/trade.csv", parse_dates=["date"])
first = df["series_id"].iloc[0]
rows = df.index[df["series_id"] == first]
df = df.drop(rows[len(rows) // 2])  # remove a month in the middle
df.loc[rows[-1], "value"] = -5  # impossible negative trade value
df.to_csv("data/processed/trade_corrupted.csv", index=False)
print("Wrote data/processed/trade_corrupted.csv (now run: make validate-bad)")
