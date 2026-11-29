"""Turn the raw Statistics Canada files into one tidy file: date, series_id, value, status.

Table 12-10-0163-01 is published as "as displayed" CSV files: one block of month columns per
product group, and one row per trade flow, basis and seasonal adjustment. The table has two
downloads (1988-2004 and 2005 onward); this module reads both and joins them.

python -m src.data.clean            # write data/processed/trade.csv
python -m src.data.clean --list     # show every product group found in the files
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import load_config

FLOWS = ("Import", "Export")
UPDATES = Path("data/raw/updates")  # files added later from the web page; read after the main files
MILLION = 1_000_000  # the table is published in millions of dollars


def read_wide_file(path, basis, adjustment):
    """Read ONE downloaded file. Returns rows: date, product, flow, value (CAD).

    Rows are found by their labels, not by position, so a change in row order is caught.
    Where a product name appears twice (a group with a single child), the later block is the
    narrower one and is the one kept.
    """
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    product_row = next(r for r in rows if r and r[2:3] and r[2].startswith("North American"))
    header_row = next(r for r in rows if r and r[0] == "Trade")
    months = pd.to_datetime(header_row[3:], format="%B %Y")
    starts = [c for c in range(3, len(product_row)) if product_row[c]]
    ends = starts[1:] + [len(product_row)]
    blocks = {product_row[s]: (s, e) for s, e in zip(starts, ends, strict=True)}

    flow, current_basis, out = None, None, []
    for r in rows[rows.index(header_row) + 2 :]:
        if not r or not r[2]:
            break  # end of the data rows
        flow = r[0] or flow
        current_basis = r[1] or current_basis
        if flow not in FLOWS or current_basis != basis or r[2] != adjustment:
            continue
        for product, (s, e) in blocks.items():
            raw = pd.Series([x.replace(",", "") for x in r[s:e]]).replace("..", np.nan)
            out.append(
                pd.DataFrame(
                    {
                        "date": months[s - 3 : e - 3],
                        "product": product,
                        "flow": flow,
                        "value": pd.to_numeric(raw, errors="coerce").to_numpy() * MILLION,
                    }
                )
            )
    if not out:
        sys.exit(f"No rows found for basis '{basis}', adjustment '{adjustment}' in {path}")
    return pd.concat(out, ignore_index=True)


def load_raw(cfg):
    d = cfg["data"]
    files = list(d["raw_files"]) + sorted(UPDATES.glob("*.csv"))  # later files win
    parts = [read_wide_file(p, d["basis"], d["adjustment"]) for p in files]
    tidy = pd.concat(parts, ignore_index=True)
    tidy["series_id"] = tidy["product"] + " | " + tidy["flow"]
    tidy["status"] = ""
    return tidy[["date", "series_id", "value", "status"]]


def main(list_only=False):
    cfg = load_config()
    tidy = load_raw(cfg)
    if list_only:
        summary = tidy.groupby("series_id").agg(
            first=("date", "min"),
            last=("date", "max"),
            months=("date", "nunique"),
            mean_value=("value", "mean"),
        )
        print(summary.sort_values("mean_value", ascending=False).to_string())
        return
    tidy = tidy[tidy["series_id"].isin(cfg["series"])]
    tidy = tidy.drop_duplicates(["series_id", "date"], keep="last")
    tidy = tidy.sort_values(["series_id", "date"])
    out = Path(cfg["data"]["processed_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(out, index=False)
    print(f"Wrote {len(tidy)} rows for {tidy['series_id'].nunique()} series to {out}")


if __name__ == "__main__":
    main(list_only="--list" in sys.argv)
