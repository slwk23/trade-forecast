import pandas as pd

from src.monitoring import signals as S


def test_drift_detects_a_shock(trade_df):
    ref = S.reference_stats(trade_df[trade_df["date"] < "2020-01-01"])
    calm = S.drift_for_month(trade_df, "2022-06-01", ref, 3.0)
    shocked = trade_df.copy()
    shocked.loc[shocked["date"] == "2022-06-01", "value"] *= 0.5  # sudden 50% drop
    shock = S.drift_for_month(shocked, "2022-06-01", ref, 3.0)
    assert calm["share_drifting"] == 0
    assert shock["share_drifting"] == 1


def test_consecutive_rule():
    s = pd.Series([0.8, 1.2, 0.9, 1.1, 1.3])
    assert S.consecutive_above(s, 1.0, 2).tolist() == [False, False, False, False, True]


def test_forecast_shift_zero_when_forecast_equals_last():
    f = pd.Series({"A": 100.0, "B": 200.0})
    assert S.forecast_shift(f, f) == 0.0


def test_realised_mase_waits_for_actuals():
    hist = pd.DataFrame(
        {"series_id": ["A"], "horizon": [6], "target_month": ["2030-01-01"], "forecast": [10.0]}
    )
    actuals = pd.DataFrame(
        {"date": pd.to_datetime(["2025-01-01"]), "series_id": ["A"], "value": [9.0]}
    )
    assert S.realised_mase(hist, actuals, pd.Series({"A": 1.0})).empty
