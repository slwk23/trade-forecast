"""make monitor: compute every signal, compare with thresholds, write a status report."""

import json
from pathlib import Path

import pandas as pd

from src.common import load_config
from src.data.validate import has_errors, validate
from src.monitoring import signals as S
from src.serving.predictor import Predictor

MON = Path("reports/monitoring")


def read(path):
    return pd.read_csv(path) if Path(path).exists() else None


def main():
    cfg = load_config()
    th = cfg["monitoring"]
    p = Predictor.from_champion(cfg["outputs"]["models_dir"])
    df = pd.read_csv(cfg["data"]["processed_file"], parse_dates=["date"])
    train = df[df["date"] <= p.cfg["split"]["train_end"]]
    latest = df["date"].max()
    rows = []

    def add(signal, value, limit, alert, action):
        rows.append(
            {
                "signal": signal,
                "value": value,
                "threshold": limit,
                "status": "ALERT" if alert else "OK",
                "action": action if alert else "",
            }
        )

    ok = not has_errors(validate(df, p.series, cfg["schema"], min_months=p.window + 1))
    add(
        "data_quality",
        "pass" if ok else "fail",
        "no hard errors",
        not ok,
        "Reject the data, do not forecast, investigate upstream",
    )

    d = S.drift_for_month(df, latest, S.reference_stats(train), th["drift_z"])
    add(
        "input_drift_share",
        round(d["share_drifting"], 3),
        th["drift_share_limit"],
        d["share_drifting"] > th["drift_share_limit"],
        f"Investigate; mark forecasts low confidence ({d['drifting_series']})",
    )

    history = read(MON / "forecast_history.csv")
    if history is not None:
        newest = history[history["run_time"] == history["run_time"].max()]
        h1 = newest[newest["horizon"] == 1].set_index("series_id")["forecast"]
        last = df[df["date"] == latest].set_index("series_id")["value"]
        shift = S.forecast_shift(h1, last)
        add(
            "forecast_shift",
            round(shift, 3),
            th["forecast_shift_limit"],
            shift > th["forecast_shift_limit"],
            "Investigate; consider retraining policy",
        )

        scales = pd.read_csv(p.folder / "mase_scales.csv", index_col=0).iloc[:, 0]
        mase = S.realised_mase(history, df, scales)
        MON.mkdir(parents=True, exist_ok=True)
        if len(mase) and 1 in mase.columns:
            n = th["mase_consecutive"]
            sustained = bool(S.consecutive_above(mase[1], th["mase_limit"], n).iloc[-1])
            add(
                "realised_mase_h1",
                round(float(mase[1].iloc[-1]), 3),
                th["mase_warn"],
                bool(mase[1].iloc[-1] > th["mase_warn"]),
                "Investigate this month; retrain if it repeats",
            )
            add(
                "realised_mase_sustained",
                f"{n} months above {th['mase_limit']}" if sustained else "no",
                th["mase_limit"],
                sustained,
                "Retrain; roll back if the new model is worse",
            )
            mase.to_csv(MON / "realised_mase.csv")
        else:
            add("realised_mase_h1", "no actuals yet", th["mase_limit"], False, "")

        cover = S.interval_coverage(history, df, horizon=1, last_n_months=6)
        if cover is None:
            add("interval_coverage_h1", "no actuals yet", th["interval_coverage_min"], False, "")
        else:
            add(
                "interval_coverage_h1",
                round(cover, 3),
                th["interval_coverage_min"],
                cover < th["interval_coverage_min"],
                "Recalibrate the intervals; retrain",
            )
        flagged = (newest[newest["horizon"] == 1]["trust_status"] != "green").mean()
        add("warning_share_h1", round(float(flagged), 3), "information", False, "")

    svc = S.service_stats(read(MON / "batch_log.csv"), read(MON / "api_log.csv"))
    if "batch_last_status" in svc:
        add(
            "batch_status",
            svc["batch_last_status"],
            "success",
            svc["batch_last_status"] != "success",
            "Check the job and the input data",
        )
    if "api_p95_latency_s" in svc:
        add(
            "api_p95_latency_s",
            round(svc["api_p95_latency_s"], 3),
            th["latency_p95_limit_s"],
            svc["api_p95_latency_s"] > th["latency_p95_limit_s"],
            "Check the service; roll back the image",
        )

    report = pd.DataFrame(rows)
    MON.mkdir(parents=True, exist_ok=True)
    report.to_csv(MON / "monitoring_report.csv", index=False)
    status = {
        "checked_month": latest.strftime("%Y-%m"),
        "model_run_id": p.run_id,
        "alerts": report.loc[report["status"] == "ALERT", "signal"].tolist(),
    }
    (MON / "status.json").write_text(json.dumps(status, indent=2))
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
