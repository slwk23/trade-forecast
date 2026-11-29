"""Repeat the validation-selected configuration with other random seeds, to see how much the
result depends on luck. The seeds are 7 and 123 (the selected run itself used seed 42).

python -m scripts.seed_runs
"""

from pathlib import Path

import pandas as pd
import yaml

from src.pipelines import train

SEEDS = [7, 123]


def main():
    selected = Path("models/selected.txt").read_text().strip()
    base = yaml.safe_load((Path("models") / selected / "config.yaml").read_text())
    base_name = base["run_name"]
    for seed in SEEDS:
        cfg = {**base, "run_name": f"S{seed}_{base_name}", "model": {**base["model"], "seed": seed}}
        path = Path(f"configs/experiments/S{seed}.yaml")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        train.main(str(path))
    runs = pd.read_csv("reports/experiments.csv")
    same = runs[runs["run_name"].str.contains(base_name)]
    cols = ["selection_score", "calm_mase_h1", "calm_mase_h3", "calm_mase_h6"]
    summary = same[cols].agg(["mean", "std", "min", "max"]).round(4)
    summary.to_csv("reports/seed_summary.csv")
    print(f"{len(same)} runs of {base_name} (seeds {sorted(same['seed'])}):")
    print(summary)


if __name__ == "__main__":
    main()
