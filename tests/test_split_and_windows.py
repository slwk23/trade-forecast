import numpy as np
import pandas as pd

from src.common import add_months
from src.data.split import assign_split
from src.features.windows import build_examples
from tests.conftest import SERIES

H, W = [1, 3, 6], 12


def test_targets_never_cross_blocks(trade_df):
    _, _, meta = build_examples(trade_df, SERIES, W, H)
    split = assign_split(meta, "2015-12-01", "2019-12-01", max(H))
    last_target = add_months(meta["origin"], max(H))
    assert last_target[split == "train"].max() <= pd.Timestamp("2015-12-01")
    assert meta["origin"][split == "val"].min() >= pd.Timestamp("2015-12-01")
    assert meta["origin"][split == "test"].min() >= pd.Timestamp("2019-12-01")


def test_val_targets_stay_inside_val(trade_df):
    _, _, meta = build_examples(trade_df, SERIES, W, H)
    split = assign_split(meta, "2015-12-01", "2019-12-01", max(H))
    last_target = add_months(meta["origin"], max(H))
    assert last_target[split == "val"].max() <= pd.Timestamp("2019-12-01")


def test_train_start_drops_old_origins(trade_df):
    _, _, meta = build_examples(trade_df, SERIES, W, H)
    split = assign_split(meta, "2015-12-01", "2019-12-01", max(H), train_start="2012-01-01")
    assert meta["origin"][split == "train"].min() >= pd.Timestamp("2012-01-01")


def test_targets_are_future_values(trade_df):
    X, Y, meta = build_examples(trade_df, SERIES, W, H)
    row = meta.iloc[0]
    g = trade_df[trade_df["series_id"] == row["series_id"]].set_index("date")["value"]
    for j, h in enumerate(H):
        target_month = (pd.Timestamp(row["origin"]).to_period("M") + h).to_timestamp()
        expected = np.log1p(g[target_month]) - row["last_log"]
        assert np.isclose(Y[0, j], expected, atol=1e-5)


def test_inputs_use_only_past(trade_df):
    """Changing a FUTURE value must not change today's input window."""
    X1, _, meta = build_examples(trade_df, SERIES, W, H)
    future = trade_df.copy()
    origin = meta["origin"].iloc[0]
    sid = meta["series_id"].iloc[0]
    mask = (future["series_id"] == sid) & (future["date"] > origin)
    future.loc[mask, "value"] *= 10
    X2, _, _ = build_examples(future, SERIES, W, H)
    np.testing.assert_allclose(X1[0], X2[0])


def test_seasonal_naive_is_same_month_last_year(trade_df):
    _, _, meta = build_examples(trade_df, SERIES, W, H)
    row = meta.iloc[0]
    g = trade_df[trade_df["series_id"] == row["series_id"]].set_index("date")["value"]
    month = (pd.Timestamp(row["origin"]).to_period("M") + 3 - 12).to_timestamp()
    assert np.isclose(row["snaive_h3"], g[month])
