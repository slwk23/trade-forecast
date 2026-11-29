"""Shared prediction code. The batch job and the API both call Predictor.forecast,
so they apply exactly the same checks and features as training."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.features.windows import make_window, snaive_values
from src.models.intervals import interval
from src.monitoring.trust import classify, series_z


class ContractError(ValueError):
    """Input breaks the prediction contract (returned as HTTP 400 by the API)."""


class Predictor:
    def __init__(self, model, scaler, cfg, run_id, folder=None):
        self.model, self.scaler, self.cfg, self.run_id = model, scaler, cfg, run_id
        self.folder = Path(folder) if folder else None
        self.series = cfg["series"]
        self.window = cfg["features"]["window"]
        self.horizons = cfg["features"]["horizons"]
        self.target = cfg["features"].get("target", "origin")
        self.calibration = None  # 80% interval cut-offs (calibration.json)
        self.reference = None  # normal year-over-year behaviour per series (reference_stats.csv)

    @classmethod
    def from_folder(cls, folder):
        from tensorflow import keras

        folder = Path(folder)
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        cfg["series"] = yaml.safe_load((folder / "series.yaml").read_text())["series"]
        model = keras.models.load_model(folder / "model.keras")
        predictor = cls(model, joblib.load(folder / "scaler.joblib"), cfg, folder.name, folder)
        if (folder / "calibration.json").exists():
            predictor.calibration = json.loads((folder / "calibration.json").read_text())
        if (folder / "reference_stats.csv").exists():
            predictor.reference = pd.read_csv(folder / "reference_stats.csv", index_col=0)
        return predictor

    @classmethod
    def from_champion(cls, models_dir="models"):
        run_id = (Path(models_dir) / "champion.txt").read_text().strip()
        return cls.from_folder(Path(models_dir) / run_id)

    def warm_up(self):
        """One throw-away prediction: the first call to Keras is slow, later calls are not."""
        n_features = self.window + 2 + len(self.series)
        self.model.predict(np.zeros((1, n_features), dtype="float32"), verbose=0)

    def metrics(self):
        if self.folder and (self.folder / "metrics.json").exists():
            return json.loads((self.folder / "metrics.json").read_text())
        return {}

    def check_history(self, series_id, history):
        """history: DataFrame with columns month (Timestamp) and value."""
        if series_id not in self.series:
            raise ContractError(f"Unknown series_id '{series_id}'")
        need = self.window + 1
        if len(history) < need:
            raise ContractError(f"Need at least {need} months of history, got {len(history)}")
        h = history.sort_values("month")
        if h["month"].duplicated().any():
            raise ContractError("History contains the same month twice")
        expected = pd.date_range(h["month"].iloc[0], h["month"].iloc[-1], freq="MS")
        if len(expected) != len(h):
            raise ContractError("History has gaps: months must be consecutive")
        if (h["value"] < 0).any():
            raise ContractError("Trade values must be zero or positive")
        return h

    def forecast(self, series_id, history):
        h = self.check_history(series_id, history).tail(self.window + 1)
        origin = h["month"].iloc[-1]
        values = h["value"].to_numpy()
        x, last_log = make_window(values, origin, series_id, self.series, self.window)
        change = self.model.predict(self.scaler.transform(x[None, :]), verbose=0)[0]
        if self.target == "snaive":
            base = np.log1p(snaive_values(values, self.horizons))
        else:
            base = np.full(len(self.horizons), last_log)
        forecasts = {}
        for horizon, b, c in zip(self.horizons, base, change, strict=True):
            target = (origin.to_period("M") + horizon).to_timestamp()
            point = float(np.expm1(b + c))
            entry = {"target_month": target.strftime("%Y-%m"), "value_cad": round(point, 0)}
            if self.calibration:
                lo, hi = interval(self.calibration, series_id, horizon, point)
                entry.update(lower_80=round(lo, 0), upper_80=round(hi, 0))
            forecasts[f"h{horizon}"] = entry
        return {
            "series_id": series_id,
            "origin": origin.strftime("%Y-%m"),
            "forecasts": forecasts,
            "trust": self.trust(series_id, values),
            "model_run_id": self.run_id,
        }

    def trust(self, series_id, values):
        """Series-level trust status from the latest value and the one a year earlier."""
        th = self.cfg.get("trust")
        if self.reference is None or not th:
            return None
        ref = self.reference.loc[series_id]
        z = series_z(values[-1], values[-13], ref["mean"], ref["std"])
        status, reason = classify(z, th)
        return {"status": status, "reason": reason, "series_z": round(z, 2)}
