"""Run the tariff-shock replay from the web page, in a background thread.

One job at a time. Results go to reports/monitoring/web/, so the replays you ran from the
command line (reports/monitoring/replay_*.csv) are never overwritten.
"""

import threading
from pathlib import Path

import pandas as pd

POLICIES = ["none", "scheduled", "triggered"]
OUT = Path("reports/monitoring/web")
_lock = threading.Lock()
_job = {"state": "idle", "message": "", "done": 0, "total": 0, "results": None, "request": None}


class ReplayRequestError(ValueError):
    pass


def _month(text, name):
    try:
        return pd.Period(str(text), freq="M").to_timestamp()
    except Exception as err:
        raise ReplayRequestError(f"{name} must look like 2025-02") from err


def validate(data_file, start, end, shock_start, shock_end, policies):
    """Turn the form into checked dates, or raise ReplayRequestError with a clear reason."""
    df = pd.read_csv(data_file, parse_dates=["date"], usecols=["date"])
    first, last = df["date"].min(), df["date"].max()
    start = _month(start, "Start")
    end = _month(end, "End") if end else last
    earliest = first + pd.DateOffset(years=10)
    if start < earliest:
        raise ReplayRequestError(
            f"Start must be {earliest:%Y-%m} or later: the starting model needs 10 years of data "
            f"before it (data begins {first:%Y-%m})."
        )
    if end > last:
        raise ReplayRequestError(f"End cannot be after the last month of data ({last:%Y-%m}).")
    if (end.year - start.year) * 12 + end.month - start.month < 5:
        raise ReplayRequestError("The replay needs at least 6 months between start and end.")
    shock = None
    if shock_start or shock_end:
        s, e = _month(shock_start, "Shock start"), _month(shock_end, "Shock end")
        if e < s:
            raise ReplayRequestError("Shock end is before shock start.")
        shock = (s, e)
    policies = [p for p in policies if p in POLICIES]
    if not policies:
        raise ReplayRequestError("Pick at least one retraining policy.")
    return start, end, shock, policies, last


def status():
    with _lock:
        return dict(_job)


def start_job(data_file, start, end, shock_start, shock_end, policies):
    start, end, shock, policies, _ = validate(
        data_file, start, end, shock_start, shock_end, policies
    )
    with _lock:
        if _job["state"] == "running":
            raise ReplayRequestError("A replay is already running. Wait for it to finish.")
        _job.update(
            state="running",
            message="Training the starting model (before the replay start)...",
            done=0,
            total=0,
            results=None,
            request={
                "start": f"{start:%Y-%m}",
                "end": f"{end:%Y-%m}",
                "shock": None if shock is None else [f"{shock[0]:%Y-%m}", f"{shock[1]:%Y-%m}"],
                "policies": policies,
            },
        )
    threading.Thread(target=_run, args=(start, end, shock, policies), daemon=True).start()


def _summarise(result, shock):
    r = result.copy()
    month = pd.to_datetime(r["month"])
    inside = (month >= shock[0]) & (month <= shock[1]) if shock else pd.Series(False, index=r.index)
    first = {
        c: (r.loc[r[c], "month"].min() if r[c].any() else None)
        for c in ["warn_alert", "error_alert", "drift_alert", "shift_alert"]
    }
    return {
        "first_alerts": first,
        "retrains": r.loc[r["retrained"], "month"].tolist(),
        "mase_h1_outside": _mean(r.loc[~inside, "mase_h1"]),
        "mase_h1_shock": _mean(r.loc[inside, "mase_h1"]) if shock else None,
        "months": [
            {
                "month": row.month,
                "mase_h1": None if pd.isna(row.mase_h1) else float(row.mase_h1),
                "warn": bool(row.warn_alert),
                "error": bool(row.error_alert),
                "drift": bool(row.drift_alert),
                "retrained": bool(row.retrained),
            }
            for row in r.itertuples()
        ],
    }


def _mean(series):
    series = series.dropna()
    return round(float(series.mean()), 3) if len(series) else None


def _run(start, end, shock, policies):
    try:
        from src.monitoring.replay import replay  # imported here: it loads TensorFlow

        regimes = (
            [{"name": "selected_shock", "start": str(shock[0].date()), "end": str(shock[1].date())}]
            if shock
            else []
        )
        results = {}
        for i, policy in enumerate(policies):

            def progress(done, total, policy=policy, i=i):
                with _lock:
                    _job.update(
                        done=done,
                        total=total,
                        message=f"Policy {i + 1} of {len(policies)} ({policy}): "
                        f"replaying month {done + 1} of {total}",
                    )

            with _lock:
                _job["message"] = (
                    f"Policy {i + 1} of {len(policies)} ({policy}): training the starting model..."
                )
            result = replay(
                policy,
                start=str(start.date()),
                end=str(end.date()),
                regimes=regimes,
                save_to=OUT,
                progress=progress,
            )
            results[policy] = _summarise(result, shock)
        with _lock:
            _job.update(state="done", message="Finished.", results=results)
    except Exception as err:  # shown on the page instead of crashing the server
        with _lock:
            _job.update(state="error", message=f"{type(err).__name__}: {err}")
