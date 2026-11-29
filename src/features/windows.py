"""The ONE feature function used by training, the batch job and the API."""

import numpy as np
import pandas as pd


def feature_names(series, window):
    lags = [f"rel_lag_{k}" for k in range(window, 0, -1)]
    return lags + ["month_sin", "month_cos"] + [f"is_{s}" for s in series]


def make_window(values, origin, series_id, series, window):
    """Model input for ONE series at ONE forecast origin.

    values: the last window+1 monthly values in CAD, oldest first, ending at the origin.
    Returns (x, last_log). Each past month is expressed relative to the origin month
    on the log scale, so a $50M series and a $5B series look alike to the model.
    """
    values = np.asarray(values, dtype="float64")
    if len(values) != window + 1:
        raise ValueError(f"Expected {window + 1} values, got {len(values)}")
    logs = np.log1p(values)
    last_log = logs[-1]
    relative = logs[:-1] - last_log
    month = pd.Timestamp(origin).month
    calendar = [np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)]
    one_hot = [1.0 if s == series_id else 0.0 for s in series]
    x = np.concatenate([relative, calendar, one_hot]).astype("float32")
    return x, last_log


def snaive_values(values, horizons):
    """Same month last year for each horizon, from the last values (oldest first).
    The value 12 months before origin+h is values[-1 - (12 - h)] (needs h <= 12)."""
    values = np.asarray(values, dtype="float64")
    return np.array([values[-1 - (12 - h)] for h in horizons])


def base_logs(meta, horizons, target):
    """The log value a prediction is added to: the origin value, or the seasonal naive value."""
    if target == "snaive":
        return np.column_stack([np.log1p(meta[f"snaive_h{h}"].to_numpy(float)) for h in horizons])
    return np.repeat(meta["last_log"].to_numpy(float)[:, None], len(horizons), axis=1)


def build_examples(df, series, window, horizons, target="origin"):
    """Slide along every series and create one example per forecast origin.

    X: inputs. Y: what the model learns, for each horizon h:
      target="origin": log(value at origin+h) - log(value at origin)
      target="snaive": log(value at origin+h) - log(same month last year)
    meta: one row per example with the actual values and the two baselines.
    """
    X, Y, rows = [], [], []
    max_h = max(horizons)
    start = max(window, 12)  # 12 months of history are needed for seasonal naive
    for sid in series:
        g = df[df["series_id"] == sid].sort_values("date")
        values, dates = g["value"].to_numpy(float), g["date"].to_numpy()
        for i in range(start, len(g) - max_h):
            x, last_log = make_window(values[i - window : i + 1], dates[i], sid, series, window)
            X.append(x)
            Y.append([np.log1p(values[i + h]) for h in horizons])
            row = {"series_id": sid, "origin": dates[i], "last_log": last_log}
            for h in horizons:
                row[f"actual_h{h}"] = values[i + h]
                row[f"snaive_h{h}"] = values[i + h - 12]  # same month last year
                row[f"naive_h{h}"] = values[i]  # last observed value
            rows.append(row)
    meta = pd.DataFrame(rows)
    Y = np.array(Y, dtype="float64") - base_logs(meta, horizons, target)
    return np.array(X, dtype="float32"), Y.astype("float32"), meta
