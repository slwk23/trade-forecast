import pandas as pd

from src.models.evaluate import score, seasonal_scales


def test_mase_known_answer():
    long = pd.DataFrame(
        {
            "model": "m",
            "series_id": "A",
            "horizon": 1,
            "actual": [10.0, 20.0],
            "forecast": [12.0, 18.0],
        }
    )
    out = score(long, pd.Series({"A": 4.0}), ["model"])
    assert out["MASE"].iloc[0] == 0.5  # mean |error| 2 / scale 4
    assert round(out["WAPE"].iloc[0], 4) == round(4 / 30, 4)


def test_seasonal_scale():
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    df = pd.DataFrame({"date": dates, "series_id": "A", "value": range(24)})
    assert seasonal_scales(df)["A"] == 12  # every value is 12 above last year's
