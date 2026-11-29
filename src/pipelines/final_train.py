"""make final: retrain the chosen (validation-selected) configuration on ALL pre-test data.

The selected run was trained on the training block and stopped early using the validation
block. Here the same settings are trained again on training + validation (everything up to the
end of 2023) for the same number of epochs, then registered as the model that is served and
scored once on the test block. Prediction intervals are calibrated from the SELECTED run's
out-of-sample validation errors, because the final model has seen those months.

python -m src.pipelines.final_train
"""

import datetime
import json
import logging
import shutil
from pathlib import Path

import pandas as pd
import yaml

from src.common import git_commit, load_config, set_seed, sha256
from src.data.split import assign_split
from src.features.windows import build_examples
from src.models.intervals import fit_calibration
from src.pipelines.train import fit_scaler_and_model, save_artifacts

log = logging.getLogger("pipeline")


def main(models_dir="models"):
    models_dir = Path(models_dir)
    selected_id = (models_dir / "selected.txt").read_text().strip()
    selected = models_dir / selected_id
    repo_cfg = load_config()  # interval level and frozen trust levels come from the repo config
    cfg = load_config(selected / "config.yaml")
    H, W = cfg["features"]["horizons"], cfg["features"]["window"]
    target = cfg["features"].get("target", "origin")
    metrics = json.loads((selected / "metrics.json").read_text())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)

    df = pd.read_csv(cfg["data"]["processed_file"], parse_dates=["date"])
    X, Y, meta = build_examples(df, cfg["series"], W, H, target)
    val_end = cfg["split"]["val_end"]
    # train_end = val_end: every example whose targets all lie before the test period is "train"
    split = assign_split(meta, val_end, val_end, max(H), cfg["split"].get("train_start"))
    log.info(f"examples per block: {split.value_counts().to_dict()}")
    set_seed(cfg["model"]["seed"])
    epochs = metrics["best_epoch"]
    model, scaler, _, _ = fit_scaler_and_model(cfg, X, Y, split, fixed_epochs=epochs)

    run_id = f"{datetime.datetime.now():%Y%m%d-%H%M%S}-FINAL_{cfg['run_name']}"
    final = models_dir / run_id
    tmp = models_dir / f"_tmp_{run_id}"
    tmp.mkdir(parents=True)
    try:
        scales = pd.read_csv(selected / "mase_scales.csv", index_col=0).iloc[:, 0]
        ref = pd.read_csv(selected / "reference_stats.csv", index_col=0)
        save_artifacts(tmp, model, scaler, scales, ref, selected / "config.yaml", cfg)
        val = pd.read_csv(selected / "val_forecasts.csv")
        calibration = fit_calibration(val, ref["std"], repo_cfg["intervals"]["coverage"])
        (tmp / "calibration.json").write_text(json.dumps(calibration, indent=2))
        # the trust levels live in the config the serving code reads from this folder
        served = yaml.safe_load((tmp / "config.yaml").read_text())
        served["trust"] = repo_cfg["trust"]
        served["run_name"] = f"FINAL_{cfg['run_name']}"
        (tmp / "config.yaml").write_text(yaml.safe_dump(served, sort_keys=False))
        final_metrics = {
            **metrics,
            "run_id": run_id,
            "run_name": served["run_name"],
            "final": True,
            "selected_run_id": selected_id,
            "trained_epochs": epochs,
            "trained_on": f"all examples with targets up to {val_end}",
            "git_commit": git_commit(),
            "data_sha256": sha256(cfg["data"]["processed_file"]),
        }
        (tmp / "metrics.json").write_text(json.dumps(final_metrics, indent=2))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tmp.rename(final)
    (models_dir / "champion.txt").write_text(run_id)
    print(f"Final model: {final} (served champion). Selected run was {selected_id}")
    return final


if __name__ == "__main__":
    main()
