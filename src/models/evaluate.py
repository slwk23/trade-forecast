"""Metrics, long-format forecasts and slicing by horizon and regime."""

import numpy as np
import pandas as pd

from src.common import add_months
from src.features.windows import base_logs


def seasonal_scales(train_df):
    """MASE denominator: average seasonal-naive error per series on TRAINING data."""
    s = train_df.sort_values(["series_id", "date"])
    diff = s.groupby("series_id")["value"].diff(12).abs()
    return diff.groupby(s["series_id"]).mean()


def to_values(meta, predicted_log_change, horizons, target="origin"):
    """Convert model outputs back to CAD (they are log changes from the base value)."""
    return np.expm1(base_logs(meta, horizons, target) + predicted_log_change)


def to_long(meta, forecasts, horizons, model_name):
    """One row per series x origin x horizon."""
    parts = []
    for j, h in enumerate(horizons):
        parts.append(
            pd.DataFrame(
                {
                    "model": model_name,
                    "series_id": meta["series_id"].to_numpy(),
                    "origin": meta["origin"].to_numpy(),
                    "horizon": h,
                    "target_month": add_months(meta["origin"], h).to_numpy(),
                    "actual": meta[f"actual_h{h}"].to_numpy(),
                    "forecast": forecasts[:, j],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def label_regimes(dates, regimes):
    labels = pd.Series("calm", index=dates.index)
    for r in regimes:
        labels[(dates >= r["start"]) & (dates <= r["end"])] = r["name"]
    return labels


def score(long_df, scales, by):
    """MASE (main, scale-free) and WAPE (percentage-style) for each group."""
    d = long_df.copy()
    d["abs_err"] = (d["actual"] - d["forecast"]).abs()
    d["scaled_err"] = d["abs_err"] / d["series_id"].map(scales)
    g = d.groupby(by)
    out = pd.DataFrame(
        {
            "MASE": g["scaled_err"].mean(),
            "WAPE": g["abs_err"].sum() / g["actual"].sum(),
            "n": g.size(),
        }
    )
    return out.reset_index()
