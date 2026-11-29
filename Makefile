CONFIG ?= configs/config.yaml

# Same steps as the README quick start. Needs make (Linux, macOS, WSL); on Windows run the commands directly.

setup:
	pip install -r requirements-dev.txt

# --- data ---------------------------------------------------------------------------------
snapshot:
	python -m src.data.snapshot verify
clean:
	python -m src.data.clean
validate:
	python -m src.data.validate
bad-file:
	python scripts/make_bad_file.py
validate-bad:
	python -m src.data.validate data/processed/trade_corrupted.csv

# --- experiments and selection ------------------------------------------------------------
train:
	python -m src.pipelines.train $(CONFIG)
configs:
	python -m scripts.make_experiment_configs
experiments: configs
	python -m src.pipelines.train configs/config.yaml
	python -m src.pipelines.train configs/experiments/E2.yaml
	python -m src.pipelines.train configs/experiments/E3.yaml
	python -m src.pipelines.train configs/experiments/E4.yaml
	python -m src.pipelines.train configs/experiments/E5.yaml
	python -m src.pipelines.train configs/experiments/E6.yaml
compare:
	python -m scripts.compare_runs
select:
	python -m scripts.set_champion
seeds:
	python -m scripts.seed_runs
slices:
	python -m scripts.slice_analysis
calibrate:
	python -m scripts.calibrate_thresholds --write
final:
	python -m src.pipelines.final_train
evaluate:
	python -m src.pipelines.evaluate_test
trust:
	python -m scripts.trust_evaluation

# --- serving and monitoring ---------------------------------------------------------------
forecast:
	python -m src.serving.batch_forecast
serve:
	uvicorn src.serving.app:app --port 8000
demo:
	python scripts/demo_client.py
monitor:
	python -m src.monitoring.monitor
replay:
	python -m src.monitoring.replay none
	python -m src.monitoring.replay scheduled
	python -m src.monitoring.replay triggered
	python -m scripts.compare_policies

# --- docker -------------------------------------------------------------------------------
docker-build:
	docker build -t trade-forecast .
docker-serve:
	docker run --rm -p 8000:8000 -v "$(CURDIR)/models:/app/models" -v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/reports:/app/reports" trade-forecast
docker-forecast:
	docker run --rm -v "$(CURDIR)/models:/app/models" -v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/reports:/app/reports" trade-forecast python -m src.serving.batch_forecast

# --- quality ------------------------------------------------------------------------------
lint:
	ruff check .
format:
	ruff format .
test:
	pytest -q

.PHONY: setup snapshot clean validate bad-file validate-bad train configs experiments compare select seeds slices calibrate final evaluate trust forecast serve demo monitor replay docker-build docker-serve docker-forecast lint format test
