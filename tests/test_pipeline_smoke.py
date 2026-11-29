"""End-to-end smoke test: tiny data -> train -> champion -> batch job -> API.
Needs TensorFlow (installed in CI); skipped automatically if it is missing."""

import shutil
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from tests.conftest import SCHEMA, SERIES, make_trade_data

pytest.importorskip("tensorflow")


def test_end_to_end(tmp_path, monkeypatch):
    repo = Path.cwd()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    shutil.copy(repo / "configs" / "config.yaml", "configs/config.yaml")
    cfg = yaml.safe_load(open("configs/config.yaml"))
    cfg.update(run_name="smoke")
    cfg["split"].update(train_end="2016-12-01", val_end="2020-12-01")
    cfg["model"].update(epochs=2, hidden_units=[8])
    yaml.safe_dump(cfg, open("configs/config.yaml", "w"))
    yaml.safe_dump({"series": SERIES}, open("configs/series.yaml", "w"))
    yaml.safe_dump(SCHEMA, open("configs/schema.yaml", "w"))
    Path("data/processed").mkdir(parents=True)
    make_trade_data().to_csv("data/processed/trade.csv", index=False)

    from src.pipelines import train

    folder = train.main("configs/config.yaml")
    assert (folder / "model.keras").exists() and (folder / "metrics.json").exists()
    Path("models/champion.txt").write_text(folder.name)

    from src.serving import batch_forecast

    batch_forecast.run()
    assert len(list(Path("reports/forecasts").glob("*.csv"))) == 1

    import src.serving.app as api

    monkeypatch.setattr(api, "_predictor", None)
    r = TestClient(api.app).get("/model-info")
    assert r.status_code == 200 and r.json()["horizons"] == [1, 3, 6]


def test_failed_run_leaves_no_half_written_model(tmp_path, monkeypatch):
    """A crash must not leave a model folder behind (atomic registration)."""
    repo = Path.cwd()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    shutil.copy(repo / "configs" / "config.yaml", "configs/config.yaml")
    yaml.safe_dump({"series": SERIES}, open("configs/series.yaml", "w"))
    yaml.safe_dump(SCHEMA, open("configs/schema.yaml", "w"))
    Path("data/processed").mkdir(parents=True)
    bad = make_trade_data()
    bad.loc[5, "value"] = -1
    bad.to_csv("data/processed/trade.csv", index=False)

    from src.pipelines import train

    with pytest.raises(SystemExit):
        train.main("configs/config.yaml")
    assert list(Path("models").iterdir()) == []


def test_log_file_is_detached_after_a_run(tmp_path):
    """After a run the log file must not stay attached to the root logger: its folder is renamed,
    and any later log message would try to reopen the old path and fail (seen on Windows)."""
    import logging

    from src.pipelines.train import close_log_file

    handler = logging.FileHandler(tmp_path / "pipeline.log")
    logging.getLogger().addHandler(handler)
    close_log_file(handler)
    assert handler not in logging.getLogger().handlers
