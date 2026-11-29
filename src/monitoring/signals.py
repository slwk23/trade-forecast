"""Monitoring signals. Each function returns numbers; monitor.py compares them to thresholds."""

import numpy as np
import pandas as pd


# ---- 1. Input drift (available as soon as new data is published) -------------
def yoy_change(df):
    """Year-over-year log change per series and month (removes normal seasonality)."""
    s = df.sort_values(["series_id", "date"]).copy()
    s["yoy"] = np.log1p(s["value"]) - np.log1p(s.groupby("series_id")["value"].shift(12))
    return s.dropna(subset=["yoy"])


def reference_stats(train_df):
    """Normal behaviour learned from the training period."""
    return yoy_change(train_df).groupby("series_id")["yoy"].agg(["mean", "std"])


def drift_for_month(df, month, ref, z_limit):
    """Share of series whose year-over-year change is unusually far from normal."""
    month = pd.Timestamp(month)
    cur = yoy_change(df[df["date"] <= month])
    cur = cur[cur["date"] == month].set_index("series_id")["yoy"]
    z = ((cur - ref["mean"].reindex(cur.index)) / ref["std"].reindex(cur.index)).abs()
    flagged = z[z > z_limit].sort_values(ascending=False)
    return {
        "month": month,
        "share_drifting": float((z > z_limit).mean()),
        "drifting_series": "; ".join(flagged.index[:5]),
    }


# ---- 2. Prediction behaviour (available at forecast time) ---------------------
def forecast_shift(forecasts_h1, last_actuals):
    """Average size of the predicted 1-month move, on the log scale.
    forecasts_h1 and last_actuals: Series indexed by series_id."""
    ratio = np.log1p(forecasts_h1) - np.log1p(last_actuals.reindex(forecasts_h1.index))
    return float(ratio.abs().mean())


# ---- 3. Service (batch job and API logs) ---------------------------------------
def service_stats(batch_log, api_log):
    out = {}
    if batch_log is not None and len(batch_log):
        last = batch_log.iloc[-1]
        out["batch_last_status"] = last["status"]
        out["batch_last_duration_s"] = float(last["duration_s"])
    if api_log is not None and len(api_log):
        out["api_p95_latency_s"] = float(api_log["latency_s"].quantile(0.95))
        out["api_error_rate"] = float((api_log["status_code"] >= 500).mean())
    return out


# ---- 4. Model quality (only when actuals are published: labels arrive late) ---
def realised_mase(history, actuals, scales):
    """MASE per target month and horizon, once the actual values exist."""
    a = actuals.rename(columns={"date": "target_month", "value": "actual"})
    h = history.copy()
    h["target_month"] = pd.to_datetime(h["target_month"])
    j = h.merge(a[["series_id", "target_month", "actual"]], on=["series_id", "target_month"])
    if j.empty:
        return pd.DataFrame()
    j["scaled_err"] = (j["actual"] - j["forecast"]).abs() / j["series_id"].map(scales)
    return j.groupby(["target_month", "horizon"])["scaled_err"].mean().unstack("horizon")


def interval_coverage(history, actuals, horizon=1, last_n_months=6):
    """Share of the most recent realised forecasts whose actual value fell inside the 80%
    interval. Returns None until at least one forecast can be scored."""
    if "lower_80" not in history.columns:
        return None
    h = history[history["horizon"] == horizon].copy()
    h["target_month"] = pd.to_datetime(h["target_month"])
    a = actuals.rename(columns={"date": "target_month", "value": "actual"})
    j = h.merge(a[["series_id", "target_month", "actual"]], on=["series_id", "target_month"])
    if j.empty:
        return None
    recent = sorted(j["target_month"].unique())[-last_n_months:]
    j = j[j["target_month"].isin(recent)]
    return float(((j["actual"] >= j["lower_80"]) & (j["actual"] <= j["upper_80"])).mean())


def consecutive_above(series, limit, n):
    """True where the value has been above the limit for n months in a row."""
    above = (series > limit).astype(int)
    return above.rolling(n).sum() == n
