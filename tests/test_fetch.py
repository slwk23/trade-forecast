"""Automatic fetch: a fake Statistics Canada full-table ZIP is read, filtered and added offline."""

import zipfile

import pandas as pd
import pytest

from src.data.fetch import FetchError, read_full_table, run, to_as_displayed
from src.data.update import read_new_rows
from tests.conftest import SCHEMA, SERIES, make_trade_data

NAPCS = "North American Product Classification System (NAPCS 2017)"


def fake_full_table(path, data, scale="millions", product_col=NAPCS):
    """Write a ZIP in the full-table layout, with extra rows the fetch must ignore."""
    rows = []
    for r in data.itertuples():
        product, flow = r.series_id.split(" | ")
        labels = [f"{product} [C{ord(product[0])}]"]  # the full table adds a code to each label
        if r.series_id == SERIES[0]:
            labels.append(f"{product} [{ord(product[0])}1]")  # group with a single child
        for label in labels:
            for basis, adjustment, factor in [
                ("Balance of payments", "Unadjusted", 1.0),
                ("Customs", "Unadjusted", 2.0),  # other basis: must be ignored
                ("Balance of payments", "Seasonally adjusted", 3.0),  # must be ignored
            ]:
                rows.append(
                    {
                        "REF_DATE": r.date.strftime("%Y-%m"),
                        "GEO": "Canada",
                        "Trade": flow,
                        "Basis": basis,
                        "Seasonal adjustment": adjustment,
                        product_col: label,
                        "SCALAR_FACTOR": scale,
                        "VECTOR": "v1",
                        "VALUE": r.value * factor / 1e6,
                    }
                )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("12100163.csv", pd.DataFrame(rows).to_csv(index=False))
        z.writestr("12100163_MetaData.csv", "not used")
    return path


def cfg_for(tmp_path, current):
    processed = tmp_path / "trade.csv"
    current.to_csv(processed, index=False)
    data = {"basis": "Balance of payments", "adjustment": "Unadjusted", "processed_file": processed}
    return {"series": SERIES, "schema": SCHEMA, "data": data}


def test_full_table_is_filtered_and_round_trips(tmp_path):
    full = make_trade_data()
    cfg = cfg_for(tmp_path, full)
    rows = read_full_table(fake_full_table(tmp_path / "t.zip", full), cfg, recent_months=13)
    assert rows["date"].nunique() == 13  # only the recent months are kept
    assert len(rows) == 13 * len(SERIES)  # other basis and adjustment rows are dropped
    candidate = tmp_path / "fetched.csv"
    candidate.write_bytes(to_as_displayed(rows, cfg))
    back = read_new_rows(candidate, cfg)  # the same parser as a manual upload
    expected = full[full["date"] >= rows["date"].min()]
    merged = back.merge(expected, on=["series_id", "date"], suffixes=("_new", "_old"))
    assert len(merged) == len(expected)
    assert ((merged["value_new"] - merged["value_old"]).abs() < 1).all()


def test_dry_run_reports_new_months_without_changing_data(tmp_path):
    full = make_trade_data()
    last = full["date"].max()
    current = full[full["date"] < last - pd.DateOffset(months=1)]  # missing 2 months
    cfg = cfg_for(tmp_path, current)
    summary = run(source=fake_full_table(tmp_path / "t.zip", full), dry_run=True, cfg=cfg)
    assert summary["months_added"] == 2
    assert pd.read_csv(cfg["data"]["processed_file"])["date"].max() < str(last.date())


def test_unexpected_file_is_rejected(tmp_path):
    full = make_trade_data()
    cfg = cfg_for(tmp_path, full)
    with pytest.raises(FetchError, match="millions"):
        read_full_table(fake_full_table(tmp_path / "a.zip", full, scale="thousands"), cfg)
    with pytest.raises(FetchError, match="not found"):
        read_full_table(fake_full_table(tmp_path / "b.zip", full, product_col="Product"), cfg)
    cfg["data"]["basis"] = "Customs basis"  # a label the file does not use
    with pytest.raises(FetchError, match="The file has flows"):
        read_full_table(fake_full_table(tmp_path / "c.zip", full), cfg)
