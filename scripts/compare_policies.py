"""Summarise the three replay runs: error during and after the shock, and retrain count."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import load_config

SHOCK = load_config().get("replay", {}).get("shock_regime", "tariffs_2025")
frames = [
    pd.read_csv(f"reports/monitoring/replay_{p}.csv") for p in ["none", "scheduled", "triggered"]
]
allp = pd.concat(frames)
allp["phase"] = allp["regime"].where(allp["regime"] == SHOCK, "other")
summary = allp.groupby(["policy", "phase"])["mase_h1"].mean().unstack()
summary["retrains"] = allp.groupby("policy")["retrained"].sum()
summary.round(3).to_csv("reports/monitoring/policy_comparison.csv")
print(summary.round(3))

Path("reports/figures").mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 4))
for p, g in allp.groupby("policy"):
    ax.plot(pd.to_datetime(g["month"]), g["mase_h1"], label=p)
first_drift = frames[0].loc[frames[0]["drift_alert"], "month"].min()
if isinstance(first_drift, str):
    ax.axvline(pd.Timestamp(first_drift), linestyle="--", color="grey", label="first drift alert")
ax.set_ylabel("MASE, horizon 1")
ax.legend()
fig.tight_layout()
fig.savefig("reports/figures/replay_policies.png", dpi=150)
