"""80% prediction intervals, calibrated on out-of-sample VALIDATION errors.

Errors are measured on the log scale and divided by how variable each series normally is
(the spread of its year-over-year change in the training years), so more variable series get
wider intervals. The cut-offs are empirical quantiles, separately for each horizon.
"""

import numpy as np
import pandas as pd


def fit_calibration(val_forecasts, ref_std, coverage=0.8, model="keras"):
    """val_forecasts: long table with series_id, horizon, actual, forecast (validation only)."""
    d = val_forecasts[val_forecasts["model"] == model].copy()
    d["z"] = (np.log1p(d["actual"]) - np.log1p(d["forecast"])) / d["series_id"].map(ref_std)
    tail = (1 - coverage) / 2
    quantiles = {
        f"h{int(h)}": [float(g["z"].quantile(tail)), float(g["z"].quantile(1 - tail))]
        for h, g in d.groupby("horizon")
    }
    return {
        "coverage": coverage,
        "sigma": {sid: float(s) for sid, s in ref_std.items()},
        "quantiles": quantiles,
        "n_validation_errors": int(len(d)),
    }


def interval(calibration, series_id, horizon, forecast):
    """Lower and upper bound (CAD) around one point forecast."""
    lo, hi = calibration["quantiles"][f"h{horizon}"]
    sigma = calibration["sigma"][series_id]
    centre = np.log1p(forecast)
    return float(np.expm1(centre + lo * sigma)), float(np.expm1(centre + hi * sigma))


def coverage_table(long_df, calibration, model="keras"):
    """Share of actual values inside the interval, by horizon (target is the nominal level)."""
    d = long_df[long_df["model"] == model].copy()
    bounds = [
        interval(calibration, s, int(h), f)
        for s, h, f in zip(d["series_id"], d["horizon"], d["forecast"], strict=True)
    ]
    d["lower"], d["upper"] = [b[0] for b in bounds], [b[1] for b in bounds]
    d["inside"] = (d["actual"] >= d["lower"]) & (d["actual"] <= d["upper"])
    return d, d.groupby("horizon")["inside"].mean()


def to_frame(calibration):
    return pd.DataFrame(calibration["quantiles"], index=["lower_q", "upper_q"]).T
