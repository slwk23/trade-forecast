"""Apply the written selection rule and write models/champion.txt.

Rule (validation only): lowest selection_score (mean MASE at h1 and h3); ties (within 0.005)
are broken by smaller worst-regime MASE, then by the simpler model (fewer hidden units).
Only the E-runs compete; the champion is later retrained on all pre-test data (make final).
Pass a run_id to choose by hand instead:  python scripts/set_champion.py <run_id>
"""

import ast
import sys
from pathlib import Path

import pandas as pd

runs = pd.read_csv("reports/experiments.csv")
runs = runs[runs["run_name"].str.match(r"^E\d")]  # seed repeats show variance, not new designs
if len(sys.argv) > 1:
    choice = sys.argv[1]
else:
    best = runs["selection_score"].min()
    tied = runs[runs["selection_score"] <= best + 0.005].copy()
    tied["size"] = tied["hidden_units"].map(lambda s: sum(ast.literal_eval(s)))
    tied["worst"] = tied["worst_regime_mase"].fillna(1e9)
    choice = tied.sort_values(["worst", "size"]).iloc[0]["run_id"]
Path("models/selected.txt").write_text(choice)
Path("models/champion.txt").write_text(choice)  # replaced by the final model after `make final`
print(f"Selected on validation: {choice}")
