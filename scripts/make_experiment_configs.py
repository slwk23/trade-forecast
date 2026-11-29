"""Write one config file per experiment. Every run changes ONE design choice from E1.

python -m scripts.make_experiment_configs
"""

import copy
from pathlib import Path

import yaml

EXPERIMENTS = {
    "E2": ("E2_larger_dropout", {"model": {"hidden_units": [64, 32], "dropout": 0.1}}),
    "E3": ("E3_seasonal_correction", {"features": {"target": "snaive"}}),
    "E4": ("E4_window24", {"features": {"window": 24}}),
    "E5": ("E5_recent_years", {"split": {"train_start": "2008-01-01"}}),
    # E6 is not one-factor: it combines the two single changes that helped most (E2 and E4)
    "E6": (
        "E6_larger_window24",
        {"model": {"hidden_units": [64, 32], "dropout": 0.1}, "features": {"window": 24}},
    ),
}


def merge(base, change):
    for key, value in change.items():
        if isinstance(value, dict):
            merge(base[key], value)
        else:
            base[key] = value


def main():
    base = yaml.safe_load(Path("configs/config.yaml").read_text())
    out = Path("configs/experiments")
    out.mkdir(parents=True, exist_ok=True)
    for key, (name, change) in EXPERIMENTS.items():
        cfg = copy.deepcopy(base)
        cfg["run_name"] = name
        merge(cfg, change)
        (out / f"{key}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"Wrote {out / f'{key}.yaml'}")


if __name__ == "__main__":
    main()
