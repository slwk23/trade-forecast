"""Print the experiment table sorted by the selection rule (lowest mean MASE at h1 and h3 on
CALM validation months), next to the three baselines."""

import pandas as pd

runs = pd.read_csv("reports/experiments.csv")
cols = ["run_name", "seed", "selection_score"]
cols += [f"calm_mase_h{h}" for h in (1, 3, 6)]
cols += [f"val_mase_h{h}" for h in (1, 3, 6)]
cols += ["worst_regime_mase", "best_epoch"]
table = runs[cols].sort_values("selection_score")
base = runs.iloc[-1]  # the baselines do not depend on the run
print(table.round(3).to_string(index=False))
print("\nBaselines on ALL validation months (MASE at h1, h3, h6):")
for name in ["ets", "seasonal_naive", "naive"]:
    print(f"  {name:15s}", [round(float(base[f"{name}_mase_h{h}"]), 3) for h in (1, 3, 6)])
table.to_csv("reports/experiment_comparison.csv", index=False)
