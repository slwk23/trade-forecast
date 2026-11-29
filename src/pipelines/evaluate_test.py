"""make evaluate: score the served FINAL model once on the held-out test block (2024 onward),
next to the baselines, and check the prediction intervals. Run this only after `make final`."""

from pathlib import Path

import pandas as pd

from src.common import load_config
from src.data.split import assign_split
from src.features.windows import build_examples
from src.models.intervals import coverage_table
from src.pipelines.train import evaluate_block
from src.serving.predictor import Predictor


def main():
    cfg = load_config()
    p = Predictor.from_champion(cfg["outputs"]["models_dir"])
    df = pd.read_csv(cfg["data"]["processed_file"], parse_dates=["date"])
    H, W = p.horizons, p.window
    X, Y, meta = build_examples(df, p.series, W, H, p.target)
    val_end = p.cfg["split"]["val_end"]
    split = assign_split(meta, p.cfg["split"]["train_end"], val_end, max(H))
    te = (split == "test").to_numpy()
    scales = pd.read_csv(p.folder / "mase_scales.csv", index_col=0).iloc[:, 0]
    long, by_h, by_r, calm_h = evaluate_block(
        p.model, p.scaler, X[te], meta[te], H, cfg["regimes"], scales, df, val_end, p.target
    )
    out = Path(cfg["outputs"]["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    by_h.to_csv(out / "test_by_horizon.csv", index=False)
    by_r.to_csv(out / "test_by_regime.csv", index=False)
    long.to_csv(out / "test_forecasts.csv", index=False)
    print("Test MASE by horizon (lower is better):")
    print(by_h.pivot(index="horizon", columns="model", values="MASE").round(3))
    print("\nTest MASE by regime:")
    print(by_r.pivot(index="regime", columns="model", values="MASE").round(3))
    if p.calibration:
        detail, cover = coverage_table(long, p.calibration)
        detail.to_csv(out / "test_intervals.csv", index=False)
        cover.rename("coverage").to_csv(out / "test_interval_coverage.csv")
        print(f"\n80% interval coverage on test (target 0.80):\n{cover.round(3)}")


if __name__ == "__main__":
    main()
