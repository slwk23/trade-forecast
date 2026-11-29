"""Set warning levels from CALM validation months, then freeze them in configs/config.yaml.

Run after choosing the champion and BEFORE looking at the test period. Shock months are left
out on purpose: they would raise the thresholds and hide the next shock.

python -m scripts.calibrate_thresholds          # print suggestions
python -m scripts.calibrate_thresholds --write  # also write them into configs/config.yaml
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import load_config
from src.models.evaluate import label_regimes
from src.monitoring import signals as S
from src.serving.predictor import Predictor


def main(write=False):
    cfg = load_config()
    selected = Path(cfg["outputs"]["models_dir"]) / "selected.txt"
    p = Predictor.from_folder(Path(cfg["outputs"]["models_dir"]) / selected.read_text().strip())
    df = pd.read_csv(cfg["data"]["processed_file"], parse_dates=["date"])
    train_end, val_end = (
        pd.Timestamp(p.cfg["split"]["train_end"]),
        pd.Timestamp(p.cfg["split"]["val_end"]),
    )
    ref = S.reference_stats(df[df["date"] <= train_end])
    months = pd.Series(
        sorted(df.loc[(df["date"] > train_end) & (df["date"] <= val_end), "date"].unique())
    )
    calm = months[label_regimes(months, cfg["regimes"]) == "calm"]

    # 1. how far each series is from normal in each calm month
    yoy = S.yoy_change(df)
    yoy = yoy[yoy["date"].isin(calm)]
    z = ((yoy["yoy"] - yoy["series_id"].map(ref["mean"])) / yoy["series_id"].map(ref["std"])).abs()
    shares = [
        S.drift_for_month(df, m, ref, cfg["monitoring"]["drift_z"])["share_drifting"] for m in calm
    ]

    # 2. forecast behaviour and error level of the selected model in calm months
    val = pd.read_csv(p.folder / "val_forecasts.csv", parse_dates=["origin", "target_month"])
    scales = pd.read_csv(p.folder / "mase_scales.csv", index_col=0).iloc[:, 0]
    k = val[(val["model"] == "keras") & (val["horizon"] == 1)].copy()
    n = val[(val["model"] == "naive") & (val["horizon"] == 1)]
    both = k.merge(n, on=["series_id", "origin"], suffixes=("", "_n"))
    both["move"] = (np.log1p(both["forecast"]) - np.log1p(both["forecast_n"])).abs()
    both["calm"] = label_regimes(both["target_month"], cfg["regimes"]).to_numpy() == "calm"
    shift = both[both["calm"]].groupby("origin")["move"].mean()
    k["scaled"] = (k["actual"] - k["forecast"]).abs() / k["series_id"].map(scales)
    k = k[label_regimes(k["target_month"], cfg["regimes"]).to_numpy() == "calm"]
    monthly_mase = k.groupby("target_month")["scaled"].mean()

    suggested = {
        "amber_z": round(float(z.quantile(0.90)), 2),
        "red_z": round(float(z.quantile(0.99)), 2),
        # never below "two series drifting", otherwise one noisy series raises alerts
        "drift_share_limit": round(max(float(np.quantile(shares, 0.95)), 2 / len(p.series)), 3),
        "forecast_shift_limit": round(float(shift.quantile(0.95)), 3),
        # one month this bad is a warning; two months in a row above the lower level is "sustained"
        "mase_warn": round(float(monthly_mase.quantile(0.95)), 2),
        "mase_limit": round(float(monthly_mase.quantile(0.85)), 2),
        "interval_coverage_min": 0.6,
    }
    limit = suggested["mase_limit"]
    sustained = ((monthly_mase > limit) & (monthly_mase.shift(1) > limit)).sum()
    print(f"Sustained-error alarms in the {len(monthly_mase)} calm validation months: {sustained}")
    print(f"Calibrated on {len(calm)} calm validation months. Suggested values:")
    for key, value in suggested.items():
        print(f"  {key}: {value}")
    if write:
        path = Path("configs/config.yaml")
        text = path.read_text()
        for key, value in suggested.items():
            text, hits = re.subn(rf"(?m)^(\s+{key}: )[^\s#]+", rf"\g<1>{value}", text)
            if not hits:
                sys.exit(f"Key {key} not found in configs/config.yaml")
        path.write_text(text)
        print("Written to configs/config.yaml: these levels are now frozen.")


if __name__ == "__main__":
    main(write="--write" in sys.argv)
