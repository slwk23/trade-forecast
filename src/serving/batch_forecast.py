"""make forecast: the scheduled monthly batch job.

Loads the champion, validates the latest data, forecasts every series for
h = 1, 3, 6 and writes reports/forecasts/<run_date>.csv plus monitoring logs.
"""

import datetime
import sys
import time
from pathlib import Path

import pandas as pd

from src.common import load_config
from src.data.validate import has_errors, save_report, validate
from src.monitoring import signals as S
from src.monitoring.trust import classify
from src.serving.predictor import Predictor

MON = Path("reports/monitoring")


def append_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def portfolio_flags(df, predictor, th, history):
    """Two signals about ALL series together: many series moving unusually, and recent misses."""
    latest = df["date"].max()
    drift = S.drift_for_month(df, latest, predictor.reference, th["drift_z"])
    miss = False
    if history is not None and len(history):
        scales = pd.read_csv(predictor.folder / "mase_scales.csv", index_col=0).iloc[:, 0]
        mase = S.realised_mase(history, df, scales)
        if len(mase) and 1 in mase.columns:
            n = th["mase_consecutive"]
            miss = bool(S.consecutive_above(mase[1], th["mase_limit"], n).iloc[-1])
    return drift["share_drifting"] > th["drift_share_limit"], miss


def run(data_path=None):
    start = time.time()
    run_time = datetime.datetime.now().isoformat(timespec="seconds")
    cfg = load_config()
    data_path = data_path or cfg["data"]["processed_file"]
    predictor = Predictor.from_champion(cfg["outputs"]["models_dir"])
    df = pd.read_csv(data_path, parse_dates=["date"])

    results = validate(df, predictor.series, cfg["schema"], min_months=predictor.window + 1)
    if has_errors(results):
        save_report(results, MON / "rejected_input_report.csv")
        append_csv(
            pd.DataFrame(
                [
                    {
                        "run_time": run_time,
                        "model_run_id": predictor.run_id,
                        "status": "rejected",
                        "n_series": 0,
                        "duration_s": round(time.time() - start, 2),
                    }
                ]
            ),
            MON / "batch_log.csv",
        )
        sys.exit("Batch job stopped: input data failed validation (see rejected_input_report.csv)")

    th = {**cfg["monitoring"], **predictor.cfg.get("trust", cfg["trust"])}
    past = MON / "forecast_history.csv"
    drift_flag, miss_flag = portfolio_flags(
        df, predictor, th, pd.read_csv(past) if past.exists() else None
    )
    rows = []
    for sid, g in df.groupby("series_id"):
        history = g.rename(columns={"date": "month"})[["month", "value"]]
        result = predictor.forecast(sid, history)
        trust = result["trust"]
        status, reason = classify(trust["series_z"], th, drift_flag, miss_flag)
        for key, f in result["forecasts"].items():
            rows.append(
                {
                    "run_time": run_time,
                    "series_id": sid,
                    "origin": result["origin"],
                    "horizon": int(key[1:]),
                    "target_month": f["target_month"],
                    "forecast": f["value_cad"],
                    "lower_80": f.get("lower_80"),  # empty if the model has no calibration
                    "upper_80": f.get("upper_80"),
                    "trust_status": status,
                    "trust_reason": reason,
                    "model_run_id": predictor.run_id,
                }
            )
    out = pd.DataFrame(rows)
    out_dir = Path(cfg["outputs"]["reports_dir"]) / "forecasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"{datetime.date.today().isoformat()}.csv", index=False)
    append_csv(out, MON / "forecast_history.csv")
    append_csv(
        pd.DataFrame(
            [
                {
                    "run_time": run_time,
                    "model_run_id": predictor.run_id,
                    "status": "success",
                    "n_series": out["series_id"].nunique(),
                    "duration_s": round(time.time() - start, 2),
                }
            ]
        ),
        MON / "batch_log.csv",
    )
    counts = out[out["horizon"] == 1]["trust_status"].value_counts().to_dict()
    print(f"Wrote {len(out)} forecasts for origin {out['origin'].iloc[0]}; trust status: {counts}")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
