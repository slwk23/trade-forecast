"""Baselines the Keras model must beat: naive, seasonal naive and per-series ETS."""

import hashlib
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

log = logging.getLogger("pipeline")
ETS_ARGS = dict(error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=12)
CACHE = Path("data/processed/ets_cache")


def baseline_forecasts(meta, horizons, kind="snaive"):
    """kind='snaive': same month last year. kind='naive': last observed value."""
    return np.column_stack([meta[f"{kind}_h{h}"].to_numpy() for h in horizons])


def _log_series(g):
    index = pd.DatetimeIndex(g["date"], freq="MS")
    return pd.Series(np.log1p(g["value"].to_numpy(float)), index=index)


def fit_ets(df, series, fit_end):
    """Fit one ETS model per series on data up to fit_end (log scale, damped trend)."""
    fits = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sid in series:
            g = df[(df["series_id"] == sid) & (df["date"] <= fit_end)].sort_values("date")
            try:
                fits[sid] = ETSModel(_log_series(g), **ETS_ARGS).fit(disp=False).params
            except Exception as err:  # keep going: this series falls back to seasonal naive
                log.warning(f"ETS failed for {sid}: {err}")
    return fits


def _ets_forecasts_uncached(df, meta, horizons, fit_end):
    fits = fit_ets(df, sorted(meta["series_id"].unique()), fit_end)
    out = np.full((len(meta), len(horizons)), np.nan)
    history = {sid: _log_series(g.sort_values("date")) for sid, g in df.groupby("series_id")}
    max_h = max(horizons)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, (sid, origin) in enumerate(zip(meta["series_id"], meta["origin"], strict=True)):
            if sid not in fits:
                continue
            y = history[sid][: pd.Timestamp(origin)]  # only data known at the origin
            try:
                fc = ETSModel(y, **ETS_ARGS).smooth(fits[sid]).forecast(max_h)
            except Exception:
                continue
            out[i] = [np.expm1(fc.iloc[h - 1]) for h in horizons]
    fallback = baseline_forecasts(meta, horizons, "snaive")
    bad = np.isnan(out)
    if bad.any():
        log.warning(f"ETS fell back to seasonal naive for {int(bad.any(axis=1).sum())} examples")
    return np.where(bad, fallback, out)


def ets_forecasts(df, meta, horizons, fit_end, cache=True):
    """ETS forecasts for every example in meta. Parameters are fitted on data up to fit_end
    only; each forecast then uses only the history up to its own origin. Results are cached
    because they do not depend on the Keras model."""
    meta = meta.reset_index(drop=True)
    key = hashlib.sha256(
        f"{len(df)}{df['value'].sum():.0f}{fit_end}{horizons}{len(meta)}".encode()
    ).hexdigest()[:12]
    path = CACHE / f"ets_{key}.npy"
    if cache and path.exists():
        return np.load(path)
    values = _ets_forecasts_uncached(df, meta, horizons, pd.Timestamp(fit_end))
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, values)
    return values
