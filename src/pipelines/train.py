"""make train: the ONE entry point from processed data to a versioned model folder.

python -m src.pipelines.train [configs/config.yaml]
"""

import csv
import datetime
import json
import logging
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.common import git_commit, load_config, set_seed, sha256
from src.data.split import assign_split
from src.data.validate import has_errors, save_report, validate
from src.features.windows import build_examples
from src.models.baselines import baseline_forecasts, ets_forecasts
from src.models.evaluate import label_regimes, score, seasonal_scales, to_long, to_values
from src.monitoring.signals import reference_stats

log = logging.getLogger("pipeline")


def fit_scaler_and_model(cfg, X, Y, split, log_dir=None, fixed_epochs=None):
    """Fit the scaler on TRAINING rows only, then train the Keras model.

    fixed_epochs: train on the "train" rows for exactly that many epochs, with no validation
    (used for the final retrain, where the validation rows are part of the training data)."""
    from src.models.keras_model import build_model, fit

    tr = (split == "train").to_numpy()
    scaler = StandardScaler().fit(X[tr])
    m = cfg["model"]
    model = build_model(X.shape[1], Y.shape[1], m["hidden_units"], m["dropout"], m["learning_rate"])
    if fixed_epochs:
        run, best = fit(
            model, scaler.transform(X[tr]), Y[tr], None, None, m, log_dir, epochs=fixed_epochs
        )
    else:
        va = (split == "val").to_numpy()
        run, best = fit(
            model, scaler.transform(X[tr]), Y[tr], scaler.transform(X[va]), Y[va], m, log_dir
        )
    return model, scaler, run, best


def predict_values(model, scaler, X, meta, horizons, target="origin"):
    return to_values(meta, model.predict(scaler.transform(X), verbose=0), horizons, target)


def evaluate_block(model, scaler, X, meta, horizons, regimes, scales, df, ets_fit_end, target):
    """Score Keras and the three baselines (naive, seasonal naive, ETS) on the same examples."""
    meta = meta.reset_index(drop=True)
    forecasts = {
        "keras": predict_values(model, scaler, X, meta, horizons, target),
        "seasonal_naive": baseline_forecasts(meta, horizons, "snaive"),
        "naive": baseline_forecasts(meta, horizons, "naive"),
        "ets": ets_forecasts(df, meta, horizons, ets_fit_end),
    }
    long = pd.concat(
        [to_long(meta, f, horizons, name) for name, f in forecasts.items()], ignore_index=True
    )
    long["regime"] = label_regimes(long["target_month"], regimes)
    calm = long[long["regime"] == "calm"]
    return (
        long,
        score(long, scales, ["model", "horizon"]),
        score(long, scales, ["model", "regime"]),
        score(calm, scales, ["model", "horizon"]),
    )


def append_experiment(row, path):
    path = Path(path)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def mase_row(table, model, horizons):
    t = table[table["model"] == model].set_index("horizon")["MASE"]
    return {h: float(t[h]) for h in horizons}


def save_artifacts(tmp, model, scaler, scales, ref, config_path, cfg):
    model.save(tmp / "model.keras")
    joblib.dump(scaler, tmp / "scaler.joblib")
    scales.to_csv(tmp / "mase_scales.csv")
    ref.to_csv(tmp / "reference_stats.csv")
    for f in [config_path, cfg["data"]["series_file"], cfg["data"]["schema_file"]]:
        shutil.copy(f, tmp / Path(f).name)
    # serving reads "config.yaml" from the model folder, whatever the source file was called
    if Path(config_path).name != "config.yaml":
        shutil.copy(config_path, tmp / "config.yaml")


def close_log_file(handler):
    """Close the run's log file and detach it, so later log messages (from any library) do not
    try to reopen a file in a folder that has been renamed or removed."""
    logging.getLogger().removeHandler(handler)
    handler.close()


def main(config_path="configs/config.yaml"):
    cfg = load_config(config_path)
    H, W = cfg["features"]["horizons"], cfg["features"]["window"]
    target = cfg["features"].get("target", "origin")
    run_id = f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{cfg['run_name']}"
    models_dir, reports = Path(cfg["outputs"]["models_dir"]), Path(cfg["outputs"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    tmp = models_dir / f"_tmp_{run_id}"  # renamed only if every step succeeds
    tmp.mkdir(parents=True)
    file_handler = logging.FileHandler(tmp / "pipeline.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        force=True,
        handlers=[file_handler, logging.StreamHandler()],
    )
    try:
        set_seed(cfg["model"]["seed"])
        log.info("1/7 Load data")
        df = pd.read_csv(cfg["data"]["processed_file"], parse_dates=["date"])

        log.info("2/7 Validate")
        results = validate(df, cfg["series"], cfg["schema"])
        save_report(results, reports / "validation_report.csv")
        if has_errors(results):
            raise SystemExit("Validation failed: see reports/validation_report.csv")

        log.info("3/7 Build examples and split by time")
        X, Y, meta = build_examples(df, cfg["series"], W, H, target)
        split = assign_split(
            meta,
            cfg["split"]["train_end"],
            cfg["split"]["val_end"],
            max(H),
            cfg["split"].get("train_start"),
        )
        log.info(f"    examples per block: {split.value_counts().to_dict()}")

        log.info("4/7 Train")
        model, scaler, epochs, best_epoch = fit_scaler_and_model(cfg, X, Y, split, f"logs/{run_id}")

        log.info("5/7 Evaluate on validation block (this includes the ETS baseline)")
        train_df = df[df["date"] <= cfg["split"]["train_end"]]
        scales = seasonal_scales(train_df)
        va = (split == "val").to_numpy()
        long, by_h, by_r, calm_h = evaluate_block(
            model, scaler, X[va], meta[va], H, cfg["regimes"], scales, df,
            cfg["split"]["train_end"], target,
        )  # fmt: skip

        log.info("6/7 Save artifacts")
        save_artifacts(tmp, model, scaler, scales, reference_stats(train_df), config_path, cfg)
        long.to_csv(tmp / "val_forecasts.csv", index=False)
        by_h.to_csv(tmp / "val_by_horizon.csv", index=False)
        by_r.to_csv(tmp / "val_by_regime.csv", index=False)
        calm_h.to_csv(tmp / "val_calm_by_horizon.csv", index=False)
        k, kc = mase_row(by_h, "keras", H), mase_row(calm_h, "keras", H)
        short = [h for h in H if h <= 3]
        kr = by_r[(by_r["model"] == "keras") & (by_r["regime"] != "calm")]["MASE"]
        metrics = {
            "run_id": run_id,
            "run_name": cfg["run_name"],
            "git_commit": git_commit(),
            "data_sha256": sha256(cfg["data"]["processed_file"]),
            "schema_version": cfg["schema"]["schema_version"],
            "window": W,
            "target": target,
            "hidden_units": str(cfg["model"]["hidden_units"]),
            "dropout": cfg["model"]["dropout"],
            "train_start": cfg["split"].get("train_start"),
            "seed": cfg["model"]["seed"],
            "epochs_run": epochs,
            "best_epoch": best_epoch,
            "final": False,
            **{f"val_mase_h{h}": round(k[h], 4) for h in H},
            **{f"calm_mase_h{h}": round(kc[h], 4) for h in H},
            **{
                f"{name}_mase_h{h}": round(v[h], 4)
                for name in ["seasonal_naive", "naive", "ets"]
                for v in [mase_row(by_h, name, H)]
                for h in H
            },
            # the written selection rule: mean MASE at h1 and h3 on CALM validation months
            "selection_score": round(sum(kc[h] for h in short) / len(short), 4),
            "worst_regime_mase": round(float(kr.max()), 4) if len(kr) else None,
        }
        (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2))
        log.info("7/7 Register run")
    except BaseException:
        log.exception("Pipeline FAILED: no model was registered")
        close_log_file(file_handler)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    close_log_file(file_handler)
    final = models_dir / run_id
    tmp.rename(final)
    append_experiment(metrics, reports / "experiments.csv")
    print(f"Done: {final} selection score (mean calm MASE h1,h3) = {metrics['selection_score']}")
    return final


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/config.yaml")
