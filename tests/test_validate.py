from src.data.validate import has_errors, validate
from tests.conftest import SCHEMA, SERIES


def test_clean_data_passes(trade_df):
    assert not has_errors(validate(trade_df, SERIES, SCHEMA))


def test_zero_or_negative_value_fails(trade_df):
    for bad in (-1, 0):
        df = trade_df.copy()
        df.loc[10, "value"] = bad
        assert has_errors(validate(df, SERIES, SCHEMA))


def test_missing_month_fails(trade_df):
    assert has_errors(validate(trade_df.drop(index=20), SERIES, SCHEMA))


def test_missing_series_fails(trade_df):
    df = trade_df[trade_df["series_id"] != SERIES[0]]
    assert has_errors(validate(df, SERIES, SCHEMA))


def test_wrong_type_fails(trade_df):
    trade_df["value"] = trade_df["value"].astype(str)
    assert has_errors(validate(trade_df, SERIES, SCHEMA))


def test_missing_column_fails(trade_df):
    assert has_errors(validate(trade_df.drop(columns="value"), SERIES, SCHEMA))


def test_duplicate_row_fails(trade_df):
    import pandas as pd

    dup = pd.concat([trade_df, trade_df.iloc[[5]]], ignore_index=True)
    assert has_errors(validate(dup, SERIES, SCHEMA))


def test_large_jump_is_only_a_warning(trade_df):
    trade_df.loc[30, "value"] *= 100
    results = validate(trade_df, SERIES, SCHEMA)
    assert not has_errors(results)
    assert any(r["status"] == "WARNING" for r in results)
