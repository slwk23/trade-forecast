"""Do the green / amber / red labels mean anything? Evaluated on the TEST block, 1-month forecasts.

For each test month the label uses only what was known then. Then we compare the labels with
what really happened: coverage of the 80% interval and the size of the miss, per label.
Needs `make evaluate` first. We do not claim the labels work if too few forecasts are flagged.

python -m scripts.trust_evaluation
"""

from pathlib import Path

import pandas as pd

from src.common import load_config
from src.models.evaluate import label_regimes
from src.monitoring import signals as S
from src.monitoring.trust import classify, series_z

MIN_FLAGGED = 30  # fewer flagged forecasts than this cannot support any claim


def main():
    cfg = load_config()
    th = {**cfg["monitoring"], **cfg["trust"]}
    df = pd.read_csv(cfg["data"]["processed_file"], parse_dates=["date"])
    champion = Path(cfg["outputs"]["models_dir"]) / Path("models/champion.txt").read_text().strip()
    ref = pd.read_csv(champion / "reference_stats.csv", index_col=0)
    scales = pd.read_csv(champion / "mase_scales.csv", index_col=0).iloc[:, 0]
    t = pd.read_csv("reports/test_intervals.csv", parse_dates=["origin", "target_month"])
    t = t[t["horizon"] == 1].copy()
    t["scaled_err"] = (t["actual"] - t["forecast"]).abs() / t["series_id"].map(scales)

    # month-level signals, each using only data up to that month
    monthly_mase = t.groupby("target_month")["scaled_err"].mean()  # known one month later
    wide = df.pivot(index="date", columns="series_id", values="value")
    rows = []
    for origin, g in t.groupby("origin"):
        live = df[df["date"] <= origin]
        drift = S.drift_for_month(live, origin, ref, th["drift_z"])["share_drifting"]
        known = monthly_mase[monthly_mase.index <= origin]  # forecasts whose target is known
        n = th["mase_consecutive"]
        miss = bool(len(known) >= n and S.consecutive_above(known, th["mase_limit"], n).iloc[-1])
        for r in g.itertuples():
            v = wide[r.series_id][:origin]
            z = series_z(
                v.iloc[-1], v.iloc[-13], ref.loc[r.series_id, "mean"], ref.loc[r.series_id, "std"]
            )
            status, _ = classify(z, th, drift > th["drift_share_limit"], miss)
            rows.append((r.Index, status))
    t["status"] = pd.Series(dict(rows))
    t["regime"] = label_regimes(t["target_month"], cfg["regimes"]).to_numpy()
    t["outside"] = ~t["inside"]

    by_status = (
        t.groupby("status")
        .agg(n=("inside", "size"), interval_coverage=("inside", "mean"),
             miss_rate=("outside", "mean"), mean_scaled_error=("scaled_err", "mean"))
        .reindex(["green", "amber", "red"])
        .round(3)
    )  # fmt: skip
    by_regime = (
        t.assign(flagged=t["status"] != "green").groupby("regime")["flagged"].agg(["mean", "size"])
    )
    by_regime.columns = ["share_flagged", "n"]
    out = Path("reports")
    by_status.to_csv(out / "trust_by_status.csv")
    by_regime.round(3).to_csv(out / "trust_by_regime.csv")
    print("1-month test forecasts by trust status:")
    print(by_status)
    print("\nShare of forecasts flagged (amber or red), by period:")
    print(by_regime.round(3))
    flagged = int(by_status.loc[["amber", "red"], "n"].fillna(0).sum())
    if flagged < MIN_FLAGGED:
        print(f"\nOnly {flagged} forecasts were flagged: too few to claim the labels work.")
    else:
        g, f = by_status.loc["green"], t[t["status"] != "green"]
        miss_g, miss_f = g["miss_rate"], f["outside"].mean()
        print(f"\n{flagged} flagged. Miss rate: green {miss_g:.1%}, flagged {miss_f:.1%}.")


if __name__ == "__main__":
    main()
