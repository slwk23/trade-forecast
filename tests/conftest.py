"""Shared test fixtures: small synthetic data, so tests run offline in seconds."""

import numpy as np
import pandas as pd
import pytest

SERIES = ["A | Export", "B | Import", "C | Export"]
SCHEMA = {
    "schema_version": 1,
    "required_columns": ["date", "series_id", "value"],
    "min_months": 60,
    "max_abs_log_change": 1.5,
}


def make_trade_data(start="2010-01-01", months=180, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=months, freq="MS")
    rows = []
    for k, sid in enumerate(SERIES):
        base = 1e8 * (k + 1)
        season = 0.1 * np.sin(2 * np.pi * dates.month / 12)
        trend = 0.002 * np.arange(months)
        noise = rng.normal(0, 0.03, months)
        values = base * np.exp(season + trend + noise)
        rows.append(pd.DataFrame({"date": dates, "series_id": sid, "value": values}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def trade_df():
    return make_trade_data()


class StubModel:
    """Pretends to be a Keras model: predicts 'no change' and remembers its input."""

    def __init__(self, n_outputs=3):
        self.n_outputs, self.last_input = n_outputs, None

    def predict(self, X, verbose=0):
        self.last_input = np.array(X)
        return np.zeros((len(X), self.n_outputs))


class IdentityScaler:
    def transform(self, X):
        return X


@pytest.fixture
def stub_predictor():
    from src.serving.predictor import Predictor

    cfg = {"series": SERIES, "features": {"window": 12, "horizons": [1, 3, 6]}}
    return Predictor(StubModel(), IdentityScaler(), cfg, "test-run")
