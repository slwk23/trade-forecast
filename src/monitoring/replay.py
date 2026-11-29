"""make replay: replay the 2024+ period month by month as if it were live,
including the 2025 tariff shock, under three retraining policies.

    python -m src.monitoring.replay none|scheduled|triggered
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import add_months, load_config, set_seed
from src.data.split import assign_split
from src.features.windows import build_examples, make_window, snaive_values
from src.models.evaluate import label_regimes, seasonal_scales
from src.monitoring import signals as S
from src.monitoring.trust import classify, series_z
from src.pipelines.train import fit_scaler_and_model

OUT = Path("reports/monitoring")


def train_on(df_until, cfg):
    """Retrain using only data published up to now; last 12 months = early-stopping check."""
    H, W = cfg["features"]["horizons"], cfg["features"]["window"]
    end = df_until["date"].max()
    X, Y, meta = build_examples(df_until, cfg["series"], W, H, cfg["features"]["target"])
    cutoff = add_months(pd.Series([end]), -12).iloc[0]
    split = assign_split(meta, cutoff, end, max(H))
    model, scaler, _, _ = fit_scaler_and_model(cfg, X, Y, split)
    return model, scaler


def forecast_all(model, scaler, df_until, origin, cfg):
    H, W, series = cfg["features"]["horizons"], cfg["features"]["window"], cfg["series"]
    xs, bases = [], []
    for sid in series:
        values = df_until[df_until["series_id"] == sid].sort_values("date")["value"]
        recent = values.to_numpy()[-(W + 1) :]
        x, last_log = make_window(recent, origin, sid, series, W)
        xs.append(x)
        if cfg["features"]["target"] == "snaive":
            bases.append(np.log1p(snaive_values(recent, H)))
        else:
            bases.append(np.full(len(H), last_log))
    change = model.predict(scaler.transform(np.array(xs)), verbose=0)
    values = np.expm1(np.array(bases) + change)
    rows = []
    for i, sid in enumerate(series):
        for j, h in enumerate(H):
            rows.append(
                {
                    "series_id": sid,
                    "origin": origin,
                    "horizon": h,
                    "target_month": (origin.to_period("M") + h).to_timestamp(),
                    "forecast": values[i, j],
                }
            )
    return pd.DataFrame(rows)


def replay_config(config_path="configs/config.yaml"):
    """Warning levels and replay settings come from the frozen repo config; the model design
    (window, target, network, training years) comes from the validation-selected run."""
    cfg = load_config(config_path)
    selected = Path(cfg["outputs"]["models_dir"]) / "selected.txt"
    if selected.exists():
        chosen = load_config(
            Path(cfg["outputs"]["models_dir"]) / selected.read_text().strip() / "config.yaml"
        )
        cfg["model"], cfg["features"] = chosen["model"], chosen["features"]
        cfg["split"]["train_start"] = chosen["split"].get("train_start")
    cfg["features"].setdefault("target", "origin")
    return cfg


def replay(
    policy="none",
    config_path="configs/config.yaml",
    start=None,
    end=None,
    regimes=None,
    save_to=None,
    progress=None,
):
    """Replay month by month. By default the settings come from configs/config.yaml; the web
    page passes its own start, end, shock period (regimes) and output folder instead."""
    cfg = replay_config(config_path)
    if regimes is not None:
        cfg["regimes"] = regimes
    th, rp = cfg["monitoring"], cfg["replay"]
    set_seed(cfg["model"]["seed"])
    df = pd.read_csv(cfg["data"]["processed_file"], parse_dates=["date"])
    start = pd.Timestamp(start or rp["start"])
    before = df[df["date"] < start]
    ref = S.reference_stats(before)  # "normal" = everything before the replay
    scales = seasonal_scales(before)
    model, scaler = train_on(before, cfg)  # starting model: never saw the shock
    keep = df["date"] >= start
    if end is not None:
        keep &= df["date"] <= pd.Timestamp(end)
    months = sorted(df.loc[keep, "date"].unique())
    history, log = [], []
    last_retrain, mase_h1_trail = start, []

    for step, m in enumerate(map(pd.Timestamp, months)):
        if progress:
            progress(step, len(months))
        live = df[df["date"] <= m]  # month m has just been published
        drift = S.drift_for_month(live, m, ref, th["drift_z"])
        fc = forecast_all(model, scaler, live, m, cfg)
        last = live[live["date"] == m].set_index("series_id")["value"]
        shift = S.forecast_shift(fc[fc["horizon"] == 1].set_index("series_id")["forecast"], last)
        history.append(fc)
        # Actuals for month m are now known: score every earlier forecast that targeted m
        due = pd.concat(history)
        due = due[due["target_month"] == m].merge(
            live[live["date"] == m][["series_id", "value"]], on="series_id"
        )
        due["scaled_err"] = (due["value"] - due["forecast"]).abs() / due["series_id"].map(scales)
        mase = due.groupby("horizon")["scaled_err"].mean()
        mase_h1_trail.append(mase.get(1, np.nan))
        n = th["mase_consecutive"]
        error_alert = len(mase_h1_trail) >= n and all(
            v > th["mase_limit"] for v in mase_h1_trail[-n:]
        )
        warn_alert = bool(mase.get(1, 0) > th["mase_warn"])
        drift_alert = drift["share_drifting"] > th["drift_share_limit"]
        z_now = [
            series_z(
                g["value"].iloc[-1], g["value"].iloc[-13], ref.loc[sid, "mean"], ref.loc[sid, "std"]
            )
            for sid, g in live.sort_values("date").groupby("series_id")
        ]
        states = [classify(z, cfg["trust"], drift_alert, error_alert)[0] for z in z_now]
        shift_alert = shift > th["forecast_shift_limit"]

        months_since = (m.year - last_retrain.year) * 12 + m.month - last_retrain.month
        retrain = (policy == "scheduled" and months_since >= rp["retrain_every"]) or (
            policy == "triggered" and error_alert and months_since >= rp["cooldown"]
        )
        if retrain:
            model, scaler = train_on(live, cfg)
            last_retrain = m
        log.append(
            {
                "month": m.strftime("%Y-%m"),
                "policy": policy,
                "share_drifting": round(drift["share_drifting"], 3),
                "drift_alert": drift_alert,
                "forecast_shift": round(shift, 3),
                "shift_alert": shift_alert,
                **{
                    f"mase_h{h}": round(float(mase.get(h, np.nan)), 3)
                    for h in cfg["features"]["horizons"]
                },
                "warn_alert": warn_alert,
                "error_alert": error_alert,
                "share_amber": round(states.count("amber") / len(states), 3),
                "share_red": round(states.count("red") / len(states), 3),
                "retrained": retrain,
                "drifting_series": drift["drifting_series"],
            }
        )

    result = pd.DataFrame(log)
    result["regime"] = label_regimes(pd.to_datetime(result["month"]), cfg["regimes"]).to_numpy()
    out = Path(save_to) if save_to else OUT
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / f"replay_{policy}.csv", index=False)
    first = {
        c: result.loc[result[c], "month"].min()
        for c in ["drift_alert", "shift_alert", "warn_alert", "error_alert"]
    }
    print(f"Policy {policy}: first alerts {first}; retrains: {int(result['retrained'].sum())}")
    return result


if __name__ == "__main__":
    replay(sys.argv[1] if len(sys.argv) > 1 else "none")
