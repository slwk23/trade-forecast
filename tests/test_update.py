"""Adding newly published months: good files are merged, bad ones leave the data untouched."""

import pandas as pd
import pytest

from src.data.update import UpdateError, merge_and_check
from tests.conftest import SCHEMA, SERIES, make_trade_data

CFG = {"series": SERIES, "schema": SCHEMA}


def test_new_months_are_added():
    full = make_trade_data()
    last = full["date"].max()
    current = full[full["date"] < last - pd.DateOffset(months=1)]  # missing the last 2 months
    new = full[full["date"] >= last - pd.DateOffset(months=1)]
    merged, summary = merge_and_check(current, new, CFG)
    assert summary["months_added"] == 2
    assert summary["rows_added"] == 2 * len(SERIES)
    assert merged["date"].max() == last


def test_overlap_overrides_old_values_and_counts_revisions():
    full = make_trade_data()
    new = full[full["date"] >= "2024-06-01"].copy()
    new.loc[new["date"] == "2024-06-01", "value"] *= 1.1  # a revised month
    merged, summary = merge_and_check(full, new, CFG)
    assert summary["months_added"] == 0
    assert summary["values_revised"] == len(SERIES)
    assert len(merged) == len(full)


def test_gap_is_rejected():
    full = make_trade_data()
    last = full["date"].max()
    current = full[full["date"] < last - pd.DateOffset(months=2)]
    new = full[full["date"] == last]  # skips a month
    with pytest.raises(UpdateError, match="missing"):
        merge_and_check(current, new, CFG)


def test_missing_value_is_rejected():
    full = make_trade_data()
    last = full["date"].max()
    current = full[full["date"] < last]
    new = full[full["date"] == last].copy()
    new.loc[new.index[0], "value"] = float("nan")
    with pytest.raises(UpdateError):
        merge_and_check(current, new, CFG)
