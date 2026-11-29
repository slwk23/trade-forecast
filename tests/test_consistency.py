"""Training-serving consistency: the API/batch path builds EXACTLY the training input."""

import numpy as np

from src.features.windows import build_examples
from tests.conftest import SERIES


def test_serving_input_equals_training_input(trade_df, stub_predictor):
    X, _, meta = build_examples(trade_df, SERIES, 12, [1, 3, 6])
    i = 40
    sid, origin = meta["series_id"].iloc[i], meta["origin"].iloc[i]
    history = trade_df[(trade_df["series_id"] == sid) & (trade_df["date"] <= origin)]
    history = history.rename(columns={"date": "month"})[["month", "value"]]
    stub_predictor.forecast(sid, history)
    np.testing.assert_allclose(stub_predictor.model.last_input[0], X[i], rtol=1e-6)
