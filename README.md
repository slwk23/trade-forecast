# Canadian Trade Flow Forecasting System

DTI 6302 (Machine Learning Operations) course project. A small, reproducible system that
forecasts Canadian merchandise exports and imports 1, 3 and 6 months ahead, serves the forecasts
through a monthly batch job and a REST API, and watches for the moment its own forecasts stop
being dependable. The 2025 US tariff shock is replayed month by month to test the monitoring.
A small web page (served by the same API) shows which products are flagged, the forecast for each
product, the model results, the monitoring status and a shock replay for dates the user chooses.

* Authors: Salwa Kouttane and Linh Nguyen
* Repository: https://github.com/slwk23/trade-forecast

## 1. Problem, users and success criteria

**Business problem.** An analyst needs forecasts of Canadian exports and imports one, three and
six months ahead, and a warning when those forecasts can no longer be trusted.

**ML task.** Multi-horizon regression: for one series at one origin month, predict the value at
h = 1, 3 and 6 months. One global TensorFlow/Keras network is trained on all series together.

**Success criteria.**

| Criterion | Target | Result |
| --- | --- | --- |
| Model beats seasonal naive (same month last year) at h = 1 on the test months | at least 10% lower MASE | **30% lower** (1.411 vs 2.028) |
| Batch job runs end to end from one command; invalid data is rejected before forecasting | yes | yes (section 6) |
| API answers valid requests and returns clear errors for invalid ones | yes | yes (section 6) |
| Monitoring raises an alert during the 2025 tariff shock | yes | yes: one-month error warning in **April 2025** (section 7) |

The model does **not** beat a per-series ETS baseline (section 5). This is reported openly.

## 2. Architecture

```
the two Statistics Canada CSV files (project folder, listed under data.raw_files in the config)
   + data/manifest.json   (SHA-256 of every download)
   (+ data/raw/updates/*.csv: small files of newly published months, fetched automatically
      by src/data/fetch.py or uploaded from the web page)
   -> src/data/clean.py        tidy file: date, series_id, value, status
   -> src/data/validate.py     hard errors stop everything; soft warnings are reported
   -> src/features/windows.py  THE feature function (training, batch job and API all call it)
   -> src/data/split.py        split by time with gaps, so no target month is shared
   -> src/pipelines/train.py   train, score against baselines, write models/<run_id>/
   -> scripts/set_champion.py  written selection rule -> models/selected.txt
   -> src/pipelines/final_train.py   retrain on all pre-test data -> models/champion.txt
   -> src/serving/predictor.py       one Predictor class used by both jobs below
        -> src/serving/batch_forecast.py   monthly job -> reports/forecasts/<date>.csv
        -> src/serving/app.py              FastAPI + web page: /health /model-info /forecast /overview ...
   -> src/data/fetch.py        download the newly published months from Statistics Canada
   -> src/data/update.py       add newly published months (validated, then saved atomically)
   -> src/monitoring/*         signals, trust labels, monitor report, tariff-shock replay
   -> src/serving/replay_jobs.py     shock replay with dates chosen on the web page
   -> scripts/run_monthly.ps1 (.sh)  the scheduled monthly job: fetch -> batch forecast -> monitor
```

![Architecture](docs/architecture.png)

**Walkthrough.** Raw Statistics Canada files are kept as dated snapshots with a hash, cleaned
into one tidy file and validated. Features are built by one shared function, so the training code,
the batch job and the API see identical inputs. The best Keras design is chosen on validation
data only, retrained on all data before the test period and registered as the champion. The
batch job and the API load the same champion through the same `Predictor`. The monitor reads the
forecast history and the logs; the replay re-runs 2024 onward month by month to test the alerts.

### 2.1 The model

One global TensorFlow/Keras multilayer perceptron (MLP) forecasts all 72 series and all three
horizons in one pass.

* **Input (86 numbers per example).** The last 12 months as log values relative to the origin
  month (so large and small series look alike), the calendar month as sine and cosine (seasonality),
  and a one-hot code for the series (72 values).
* **Network (design E2).** Dense 64 (ReLU), dropout 0.1, dense 32 (ReLU), dropout 0.1, dense 3
  (linear): about 7,700 parameters.
* **Output.** The log change from the origin month at h = 1, 3 and 6. A forecast in dollars is the
  last value times the exponential of the change.
* **Training.** Mean absolute error loss, Adam (learning rate 0.001), batch size 64, up to 200
  epochs with early stopping (patience 10), seed 42. Splits are by time (section 4).
* **Why this design.** One shared model has more data than 72 small ones and is one thing to
  deploy, monitor and retrain; a small MLP suits a fixed 12-month window and about 460 months per
  series, and answers fast enough for the API's 1-second latency limit.
* **Limits.** It sees only the series' own past year: no prices, exchange rates or tariffs. It
  forecasts by product group, not by country. A new series needs retraining (the one-hot input).

## 3. Quick start (Windows PowerShell; Linux and macOS use `source .venv/bin/activate`)

Run everything from the project's top folder. TensorFlow's file paths are long, so on Windows
create the virtual environment at a short path (for example `C:\tfenv`) or enable long paths.

```powershell
python -m venv C:\tfenv
C:\tfenv\Scripts\Activate.ps1
pip install -r requirements-dev.txt     # requirements.txt plus pytest and ruff

# put the two Statistics Canada files in the folder and list them under data.raw_files
# in configs/config.yaml, then:
python -m src.data.snapshot verify        # raw files match data/manifest.json
python -m src.data.clean                  # raw files -> data/processed/trade.csv
python -m src.data.validate               # schema, domain and statistical checks

python -m scripts.make_experiment_configs # writes configs/experiments/E2..E6.yaml
python -m src.pipelines.train configs/config.yaml               # E1
python -m src.pipelines.train configs/experiments/E2.yaml       # and E3, E4, E5, E6
python -m scripts.compare_runs            # experiment table next to the baselines
python -m scripts.set_champion            # apply the written selection rule (validation only)
python -m scripts.seed_runs               # repeat the selected design with seeds 7 and 123
python -m scripts.calibrate_thresholds --write   # warning levels from CALM validation months
python -m src.pipelines.final_train       # retrain on all data before 2024 -> served model
python -m src.pipelines.evaluate_test     # the ONE look at the test period (2024 onward)
python -m scripts.trust_evaluation        # do the green/amber/red labels mean anything?

python -m src.data.fetch --dry-run        # newly published months: show what would be added
python -m src.data.fetch                  # ... and add them (validated first)
python -m src.serving.batch_forecast      # monthly job -> reports/forecasts/<date>.csv
.\scripts\run_monthly.ps1                 # the whole monthly job: fetch, forecast, monitor
.\scripts\schedule_monthly.ps1            # run it on the 10th of each month (-Remove to undo)
uvicorn src.serving.app:app --port 8000   # API; web page at http://localhost:8000/ , docs at /docs
python scripts/demo_client.py             # one valid and two invalid requests
python -m src.monitoring.monitor          # status report
python -m src.monitoring.replay none      # also: scheduled, triggered
python -m scripts.compare_policies        # tariff-shock comparison of the three policies
docker build -t trade-forecast .          # container (section 6): needs Docker Desktop
python scripts/make_bad_file.py           # corrupted delivery ...
python -m src.data.validate data/processed/trade_corrupted.csv   # ... is rejected
pytest -q ; ruff check .
```

With `make` (Linux, macOS, WSL): `make setup clean validate experiments compare select seeds
calibrate final evaluate trust forecast serve replay test lint`.

## 4. Data

* **Source:** Statistics Canada Table 12-10-0163-01, International merchandise trade by
  commodity, monthly. Statistics Canada Open Licence. The starting snapshot was downloaded by
  hand as two "as displayed" CSV files (1988-2004 and 2005-2026), because the website's download
  button cannot export the whole table at once. Later months are fetched automatically (below).
* **Series:** 36 product groups that do not overlap, each as an export and an import, listed in
  `configs/series.yaml`: **72 series x 464 months (January 1988 to August 2026)**, 33,408 rows.
  Basis: balance of payments (complete for every month). Adjustment: unadjusted, which keeps the
  recurring monthly pattern.
* **Snapshot and hash:** the raw files are registered with a SHA-256 hash in `data/manifest.json`
  (`python -m src.data.snapshot verify`); the two files are listed in the manifest under one
  snapshot dated 2026-11-02. Every file added later gets its own dated entry.
* **Cleaning:** values converted from millions of dollars to dollars; ".." treated as missing;
  one series per product and flow.
* **Validation (`src/data/validate.py`, `configs/schema.yaml`):** required columns, numeric
  values, valid dates, no empty values, strictly positive values (the real data never contains
  zero; the smallest value is about $300,000), no duplicates, all series present,
  no missing months, at least 60 months of history. One soft warning: 82 very large monthly
  jumps (for example the 2020 shock). Results are in `reports/validation_report.csv`.
* **Split by time with gaps.** Training: targets up to December 2017. Validation: origins from
  December 2017, targets up to December 2023. Test: origins from December 2023 (forecasting
  January 2024 onward). An example is used in a block only if all its target months fall inside
  it. Examples per block: train 24,624, validation 4,824, test 1,944; 720 fall in the gaps.
* **Regimes** are labelled periods (calm, 2018-19 tariff disputes, COVID-19, 2025 tariffs) stored
  in `configs/config.yaml`. Every metric is reported per horizon and per regime.
* **Adding newly published months (automatic).** `python -m src.data.fetch` downloads Statistics
  Canada's full-table ZIP for this table (one file at a fixed address, updated at every release),
  keeps only our 72 series (same basis and adjustment) for the most recent months, and removes the
  classification codes that the full-table file adds to each label (for example
  `Clothing, footwear and textile products [C222]`). It then adds those months through the same
  update step as a manual upload. `--dry-run` shows what would change without changing anything.
  The download is tried three times; if it fails, the data are left as they are.
* **Adding newly published months (by hand).** A small "as displayed" CSV of the latest months can
  also be uploaded on the Overview tab ("Add newly published months"), or `POST`ed to
  `/data/update` (`Content-Type: text/csv`).
* **What both routes do.** The new months are checked first: no gap in months, no missing value,
  all series present, the usual validation rules. New values replace old ones for months already
  held (revisions are counted and reported: Statistics Canada revises every month of the current
  year at each release). Adding the same months again changes nothing. The file is kept in
  `data/raw/updates/`, its SHA-256 is added to `data/manifest.json`, and `src/data/clean.py` reads
  those files after the two original downloads, so a rebuild gives the same table. Adding data
  does not retrain the model; retraining is decided by the monitoring policies (section 7).
* **Limitations:** Statistics Canada revises recent values, and the frozen table contains the
  revised history, so the replay is a little easier than real life. Values are published several
  weeks after the month ends, so a 6-month forecast can only be scored about 7 months later.

## 5. Experiments and results

All numbers are MASE (mean absolute scaled error; lower is better). MASE divides each error by
the series' typical year-over-year change in the training data, so it can be averaged across
series of very different size. **Experiment tracking:** every run gets its own folder
`models/<timestamp>-<name>/` holding the exact config, schema, metrics, log and model, TensorBoard
logs are written under `logs/` (`tensorboard --logdir logs`), and all runs are collected in
`reports/experiments.csv` and `reports/experiment_comparison.csv`. One design choice changes per
run, except E6.

| Run | What changes |
| --- | --- |
| E1 | small network (1 layer, 32 units), 12-month input |
| E2 | larger network (64, 32) with dropout 0.1 |
| E3 | predict a correction to seasonal naive instead of the change from the last value |
| E4 | 24-month input window |
| E5 | train on 2008-2017 only |
| E6 | E2 + E4 combined (not one-factor; tried after E2 and E4 helped) |

**Selection rule (written before looking at test results).** Lowest mean MASE at h = 1 and 3 on
calm validation months; ties (within 0.005) go to the smaller worst-regime MASE, then the simpler
model. COVID-19 and the 2018-19 tariffs are reported as robustness slices, not used for choosing.
Only E1-E6 compete; seed repeats show variance only.

**Validation (calm months).**

| Run | h1 | h3 | h6 | Selection score |
| --- | --- | --- | --- | --- |
| E2 larger + dropout | 1.168 | 1.440 | 1.827 | **1.304** |
| E6 E2 + 24-month window | 1.154 | 1.458 | 1.793 | 1.306 |
| E4 24-month window | 1.209 | 1.511 | 1.860 | 1.360 |
| E3 seasonal-naive correction | 1.208 | 1.535 | 1.878 | 1.372 |
| E1 small network | 1.253 | 1.528 | 1.892 | 1.390 |
| E5 2008-2017 only | 1.311 | 1.647 | 1.987 | 1.479 |

Baselines on all validation months (h1, h3, h6): ETS 1.105, 1.392, 1.699; seasonal naive 2.049,
2.087, 2.122; naive 1.479, 1.940, 2.269. These cover all months, so they are not directly
comparable with the calm-month table above.

**Seeds.** Three runs of E2 (seeds 7, 42, 123) give a selection score of 1.304 +/- 0.011 (range
1.292 to 1.315). E2 is clearly better than E4, E3, E1 and E5, but E2 and E6 (0.002 apart) are not
separable. E2 was chosen by the written rule; the final model is E2 retrained on all data before
2024.

**Test period, scored once (1,944 forecasts per horizon, 72 series).**

| Model | h1 | h3 | h6 |
| --- | --- | --- | --- |
| Naive | 1.765 | 2.290 | 2.630 |
| Seasonal naive | 2.028 | 2.094 | 2.217 |
| ETS (per series) | 1.340 | 1.650 | 1.957 |
| Keras (global, final E2) | 1.411 | 1.663 | 1.977 |

By regime: calm months Keras 1.593 and ETS 1.601 (tied); 2025 tariff months Keras 1.816, ETS
1.719, seasonal naive 1.977, naive 2.210.

**Interpretation.** The network beats naive and seasonal naive at every horizon, by about 30%
against seasonal naive at h1, so the proposal's 10% target is met. A per-series ETS model is
slightly better overall and clearly better in the 2025 tariff months. The value of the project is
the system around the model: validation, a reproducible pipeline, deployment and monitoring.

**Error analysis.** Slice tables and the worst series are in `reports/val_by_flow.csv`,
`reports/val_by_size.csv`, `reports/worst_series.csv` and `reports/figures/`.
On the validation block the five hardest series for the Keras model (highest MASE) are
pharmaceutical and medicinal products imports (3.14), basic chemicals and industrial chemical
products (2.47), passenger cars and light trucks imports (2.43), crude oil and crude bitumen
exports (2.33) and clothing, footwear and textile products imports (2.31). Their percentage errors
(WAPE: total absolute error divided by total actual value) differ a lot: the pharmaceutical,
chemicals and clothing series have a WAPE of about 10%, while crude oil exports (19.8%) and
passenger car imports (14.8%) miss the most in relative terms. A high MASE with a modest WAPE means
the series is large and fairly steady in the training years, so even a small miss is large
compared with its usual yearly change; a high WAPE means the series is genuinely volatile.

**Prediction intervals and trust status.** The API and batch job return an 80% interval and a
green/amber/red trust status per forecast. Intervals come from out-of-sample validation errors,
per horizon, scaled by how variable each series normally is.

* Interval coverage on test (target 0.80): 78.7% at h1, 80.2% at h3, 83.2% at h6.
* One-month forecasts by trust status on test:

| Status | Forecasts | Interval coverage | Miss rate | Mean scaled error |
| --- | --- | --- | --- | --- |
| green | 1,509 | 0.806 | 19.4% | 1.324 |
| amber | 428 | 0.724 | 27.6% | 1.674 |
| red | 7 | 0.429 | 57.1% | 4.195 |

* The share of forecasts flagged amber or red is 10.2% in calm months and 40.2% in the 2025
  tariff months. Only 7 red forecasts exist, so no claim is made about red beyond the direction.

## 6. Deployment

**Why a batch job plus an API.** Trade data arrives once a month, so the main job is a monthly
batch forecast of every series. The API serves one series on demand, which suits the live demo
and an analyst checking a single series. Both use the same `Predictor`, so they cannot disagree.

**Batch job:** `python -m src.serving.batch_forecast` validates the data, forecasts every series
and writes `reports/forecasts/<date>.csv` (value, 80% interval, trust status) and a line in
`reports/monitoring/batch_log.csv`. Invalid data is rejected before any forecast is made.

**Monthly job and schedule.** The job runs once a month, on the 10th at 09:00, after Statistics
Canada's monthly release (normally in the first week of the month, covering the month before
last; for example, August data was released on 6 October 2026). It runs three steps with no
manual work, and writes one log per run to `logs/monthly_<date>.log`:

1. `python -m src.data.fetch`: download and add the newly published months (section 4);
2. `python -m src.serving.batch_forecast`: forecast every series;
3. `python -m src.monitoring.monitor`: score earlier forecasts against the new actual values and
   write the monitoring report (section 7).

On Windows the job is `scripts\run_monthly.ps1`, registered with Windows Task Scheduler by
`scripts\schedule_monthly.ps1` (if the computer is off at 09:00, the task runs as soon as it is
back on; `-Remove` deletes the task). On Linux or macOS it is `scripts/run_monthly.sh` with cron
(`0 9 10 * * bash /path/to/trade-forecast/scripts/run_monthly.sh`). If the release is late or the
download fails, the data are left unchanged and the forecast runs on the data already held; the
job can be repeated with `schtasks /Run /TN TradeForecastMonthly`. The job exits with code 1 if a
step failed, and the log shows which one. Retraining is not automatic: it is a decision taken
after a sustained-error alert (section 7). For this course project the scheduled task runs on the
author's laptop and is removed after grading.

**API:** `uvicorn src.serving.app:app --port 8000`, interactive docs at `/docs`.

| Endpoint | Purpose |
| --- | --- |
| `GET /` | web page: overview of all products with an alert banner, forecast chart per product, model results, monitoring, shock replay |
| `GET /health` | status and the champion's run id (503 if no model is loaded) |
| `GET /model-info` | horizons, window, series list, training metrics |
| `POST /forecast` | forecast one series from its recent history |
| `GET /history/{series_id}` | recent values of one series, for the chart |
| `GET /overview` | every product at a glance: trust status, latest yearly change, forecast direction (the page's Overview tab and alert banner) |
| `GET /results` | the result tables from `reports/`, for the web page |
| `POST /data/update` | add newly published months from a small CSV (section 4); invalid files return 400 with the reason |
| `POST /replay`, `GET /replay/status` | start a shock replay for any dates and follow its progress (web page, "Shock replay" tab) |

**Prediction contract.** `series_id` must be one of the 72 trained series. `history` is a list of
`{"month": "YYYY-MM", "value": number}` with at least 13 consecutive months (window + 1) of
positive values. A business-rule violation (unknown series, too short, gaps, zero or negative
values) returns HTTP 400 with the reason. The same positive-value rule is applied by the data
validation, so the batch job and the API accept exactly the same inputs. A wrong type or a missing field returns 422. Every
call is logged to `reports/monitoring/api_log.csv`.

Example request and response shape:

```json
{"series_id": "<product> | <flow>", "history": [{"month": "2024-06", "value": 1500000000.0}, "..."]}
```
```json
{"series_id": "...", "origin": "2025-06",
 "forecasts": {"h1": {"target_month": "2025-07", "value_cad": 0, "lower_80": 0, "upper_80": 0},
               "h3": {"...": "..."}, "h6": {"...": "..."}},
 "trust": {"status": "green", "reason": "...", "series_z": 0.0},
 "model_run_id": "<run id>"}
```

The web page (`/`) calls these endpoints; the chart and the results tables need
`data/processed/trade.csv` and `reports/` to be present next to the running API (set `TRADE_DATA`
and `REPORTS_DIR` to point elsewhere, for example in Docker).

`python scripts/demo_client.py` sends one valid and two invalid requests and prints the answers.

**Training-serving consistency.** Both the API and the batch job build inputs with
`src/features/windows.py`, the same function the training code uses. `tests/test_consistency.py`
checks that the API builds exactly the training input for the same history.

**Docker.** One image, two jobs: the API (default) and the monthly batch forecast. Models, data and
reports are mounted from the project folder, not baked into the image. In Windows PowerShell, from
the project folder, with Docker Desktop running:

```powershell
docker build -t trade-forecast .
docker run --rm -p 8000:8000 `
  -v ${PWD}/models:/app/models -v ${PWD}/data:/app/data -v ${PWD}/reports:/app/reports `
  trade-forecast
# batch job instead: add  python -m src.serving.batch_forecast  after the image name
```

Check it with `http://localhost:8000/health` (`{"status": "ok", ...}` means the container loaded
the mounted model); the web page is at `http://localhost:8000/`. Stop any other copy of the API
first, or use `-p 8001:8000`. Checked on 16 November 2026.

**Showing the system to someone else.** The site runs on the author's computer. For a live demo,
`.\start-demo.ps1` starts the Docker container, waits until the model is loaded, and opens a
temporary public link with `cloudflared tunnel --protocol http2 --url http://localhost:8000`
(`http2` works on networks that block cloudflared's default connection type). The link changes
every time and works only while the script is running; Ctrl+C stops both. The site has no login, so while a link is
open anyone who has it can upload data and start replays: share it only with people who need it
and close the tunnel afterwards. Screenshots, a recording or the repository are safer.

**Configuration and security.** All settings are in `configs/`. The only environment variables
are `MODELS_DIR` (default `models`), `API_LOG` (default `reports/monitoring/api_log.csv`),
`TRADE_DATA` (default `data/processed/trade.csv`) and `REPORTS_DIR` (default `reports`). No
secrets, keys or private data are used or stored; the data is open. The API needs no API key
and makes no outside calls; the only outside call in the system is the monthly fetch, which
downloads Statistics Canada's public full-table file.

## 7. Monitoring

Labels arrive late, so monitoring uses proxy signals before actuals exist and real error after.

| Signal | What it shows | Limit (frozen from calm validation months) |
| --- | --- | --- |
| Data quality | the validation checks on new data | any hard error |
| Input drift share | share of series whose latest year-over-year change is unusual | 0.036 |
| Forecast shift | how far the new forecasts move from the previous ones | 0.128 |
| One-month MASE | realised error at h1 once the actual arrives (warning) | 1.68 |
| Sustained MASE | realised error above a lower limit for two months in a row | 1.41 |
| Interval coverage | share of actuals inside the 80% interval | below 0.60 |
| Trust status | series-level z-score: amber above 1.86, red above 3.41 | as stated |
| Batch status and API latency | job succeeded; 95th-percentile latency | 1.0 s |

Thresholds are calibrated on 49 calm validation months by `scripts/calibrate_thresholds.py`
(the sustained error level gives zero false alarms in 44 calm validation months) and then frozen
in `configs/config.yaml` (the values in the table must match that file: run
`python -m scripts.calibrate_thresholds --write`, then repeat the replays, before quoting results).
`python -m src.monitoring.monitor` writes
`reports/monitoring/monitoring_report.csv` and a status file with an action for each signal.

**Overview and alert banner.** The web page's Overview tab judges every product from its latest
yearly change with the trust rule (green, amber, red), sorted by severity, with filters and a
banner that counts flagged products, so an analyst can see at once which products are affected.
It is recomputed when new months are added.

**Tariff-shock replay.** `python -m src.monitoring.replay <policy>` replays January 2024
onward one month at a time, as if live, under three retraining policies: `none`, `scheduled`
(every 6 months) and `triggered` (when the error alert fires, with a 3-month cooldown).
`python -m scripts.compare_policies` compares them in `reports/monitoring/policy_comparison.csv`
and `reports/figures/replay_policies.png`.

**Replay results (2024-01 onward).** First month each alert fired, by policy:

| Policy | One-month error warning | Sustained error alert | Input drift | Forecast shift | Retrains |
| --- | --- | --- | --- | --- | --- |
| none | 2025-04 | never | 2026-03 | never | 0 |
| scheduled (every 6 months) | 2025-04 | never | 2026-03 | never | 5 (2024-07, 2025-01, 2025-07, 2026-01, 2026-07) |
| triggered (3-month cooldown) | 2025-04 | never | 2026-03 | never | 0 |

Mean h1 MASE in the replay, by period:

| Policy | Other months | 2025 tariff months | Retrains |
| --- | --- | --- | --- |
| none | 1.131 | 1.231 | 0 |
| scheduled | 1.137 | 1.249 | 5 |
| triggered | 1.131 | 1.231 | 0 |

**What this shows.**

* The first alert is the one-month error warning in **April 2025**, when the
  2025 US tariff shock shows up in the errors, and it is the first signal to fire in every policy. It fired before the input
  drift signal, which only fires in March 2026. So the success criterion is met, through the
  realised-error signal rather than a leading one.
* The input-drift and forecast-shift signals did not give an early warning. Drift fired about a
  year late and forecast shift never fired. The only early-warning value comes from the
  one-month error once the actual arrives.
* The sustained error alert (two months in a row above its limit) never fired on this run. The
  triggered policy retrains only on that alert, so it never retrained and its results are
  identical to doing nothing.
* Scheduled retraining, five times, made the model slightly worse (1.249 against 1.231 in the
  tariff months), not better. Retraining on the newest months did not help during the shock.
* **Recommended policy: triggered.** It costs nothing in quiet periods, and it would retrain if a
  sustained error appeared. The evidence for any policy is weak: the three differ by at most
  about 1.5%, and none clearly helps, so the main value of the monitor is the alert.

**Replay from the web page.** The "Shock replay" tab runs the same replay for any start month,
end month and shock period, with a choice of policies, and shows the first alerts, retrains and
error over time. Its results are written to `reports/monitoring/web/`, so the command-line
results above are not overwritten. The starting model is always trained only on data before the
chosen start, and the start must be at least 10 years after the first data month.

**First live run on new data (3 December 2026).** The monthly job fetched the newly published
September 2026 data automatically (one new month, plus 379 values Statistics Canada had revised
since the October release), forecast every series from the new origin (216 forecasts: 69 green,
2 amber, 1 red), and scored the forecasts made one month earlier against the real September
values. The one-month error warning fired (`realised_mase_h1` 1.745 against a limit of 1.68),
the sustained alert did not, and 79.2% of the actual values fell inside the 80% intervals. Under
the triggered policy this leads to a review of the affected series, not to retraining; retraining
would follow only if the next month's error is also above 1.41. The task was started by hand with
`schtasks /Run` to test the schedule; all three steps finished without error.

**Corrupted-file incident.** `python scripts/make_bad_file.py` writes a damaged delivery and
`python -m src.data.validate data/processed/trade_corrupted.csv` rejects it with a hard error,
so no forecast is produced from it.

```
positive_values          ERROR    Zero or negative trade values found
no_missing_months        ERROR    Months missing in: ['Aircraft, aircraft engines and aircraft parts | Export']
plausible_monthly_change WARNING  83 very large monthly jumps
Validation FAILED: data rejected. See reports/validation_report.csv
```

The batch job runs the same check before forecasting. Expected response: reject the delivery, keep the previous forecasts, and ask the data provider for a corrected file.

## 8. Testing and CI

`pytest -q` runs the unit tests (cleaning, validation, split and windows, baselines, metrics,
trust and intervals, snapshot hashes), the training-serving consistency test, the API contract
tests (using a stub model, no TensorFlow needed) and an end-to-end smoke test on tiny data.
`ruff check .` checks code style. GitHub Actions (`.github/workflows/ci.yml`) runs Ruff and
pytest, then builds the Docker image, on every push and pull request. This is continuous
integration only: deployment (starting the container, registering the monthly task) is done by
hand.

The suite has 41 tests, all passing at the last run, including:

* four for the data-update step (new months added, revisions counted, a gap rejected, a missing
  value rejected);
* three for the automatic fetch, run offline on a small fake Statistics Canada file (only our
  series are kept and read back correctly, a dry run changes nothing, an unexpected file is
  rejected);
* checks that zero and negative values are rejected by both the validation and the API.

The end-to-end smoke test needs TensorFlow and is skipped if it is not installed. Install the
test tools with `pip install -r requirements-dev.txt` (`requirements.txt` alone is what the
Docker image uses). CI runs on every push: https://github.com/slwk23/trade-forecast/actions


## 9. Reproducibility check

Run from a fresh clone in a new folder, following only this README, and record the result of
each step. The `models/` and `reports/` folders are not in Git, so the model is retrained from
the committed data and configs.

| Step | Command | Result |
| --- | --- | --- |
| Environment and install | `pip install -r requirements-dev.txt` | OK (Python 3.13, TensorFlow 2.21) |
| Raw files match the manifest | `python -m src.data.snapshot verify` | OK after the `.gitattributes` fix (see below) |
| Clean and validate | `python -m src.data.clean` then `python -m src.data.validate` | OK: 33,408 rows, 72 series; 1 warning (82 large monthly jumps) |
| Train the chosen design (E2) | `python -m src.pipelines.train configs/experiments/E2.yaml` | OK: selection score 1.304, the same as the original run |
| Select it and retrain the final model | `python -m scripts.set_champion` then `python -m src.pipelines.final_train` | OK: new final model `20261128-222335-FINAL_E2_larger_dropout` |
| Batch forecast | `python -m src.serving.batch_forecast` | OK: 216 forecasts from origin 2026-08 (trust: 64 green, 7 amber, 1 red) |
| API starts and is healthy | `uvicorn src.serving.app:app --port 8000`, then `/health` | OK: `{"status":"ok","model_run_id":"20261128-222335-FINAL_E2_larger_dropout"}` (run on port 8001 because 8000 was in use) |
| Monitoring report | `python -m src.monitoring.monitor` | OK: all 8 signals OK (MASE and coverage show "no actuals yet", as expected for a new install) |
| Tests and style | `pytest -q` and `ruff check .` | OK: 38 passed, 1 library warning; All checks passed! |

**Run 1: Windows.** Run on 2026-11-28 on a Windows laptop (Python 3.13, TensorFlow 2.21) from a
fresh clone of the GitHub repository (table above). Retraining from scratch gave the same
validation score as the original run (1.304), so the pipeline is reproducible on the same machine.

**Run 2: macOS.** Run on 2026-11-29 on macOS (Python 3.12, TensorFlow 2.16.2) from a clean source
snapshot in a new folder.

| Step | Command | Result |
| --- | --- | --- |
| Environment and install | `pip install -r requirements-dev.txt` | OK (Python 3.12, TensorFlow 2.16.2) |
| Raw files match the manifest | `python -m src.data.snapshot verify` | OK: Raw files match the manifest. |
| Clean and validate | `python -m src.data.clean` then `python -m src.data.validate` | OK: 33,408 rows, 72 series; 1 warning (82 large monthly jumps) |
| Train the chosen design (E2) | `python -m src.pipelines.train configs/experiments/E2.yaml` | OK: selection score 1.3035, rounded to 1.304 |
| Repeat selected design with seeds | `python -m scripts.seed_runs` | OK: mean selection score 1.2986; scores 1.2927 to 1.3035 |
| Select it and retrain the final model | `python -m scripts.set_champion` then `python -m src.pipelines.final_train` | OK: new final model `20261129-104440-FINAL_E2_larger_dropout` |
| Test evaluation | `python -m src.pipelines.evaluate_test` | OK: h1 MASE 1.418, h3 MASE 1.686, h6 MASE 1.954; interval coverage 79.2%, 80.2%, 82.9% |
| Trust evaluation | `python -m scripts.trust_evaluation` | OK: 435 flagged; tariff-month share 40.2% versus 10.2% calm |
| Batch forecast | `python -m src.serving.batch_forecast` | OK: 216 forecasts from origin 2026-08 (trust: 64 green, 7 amber, 1 red) |
| API starts and is healthy | `uvicorn src.serving.app:app --port 8000`, then `/health` | OK: `{"status":"ok","model_run_id":"20261129-104440-FINAL_E2_larger_dropout"}` |
| API demo | `python scripts/demo_client.py` | OK: valid request returned HTTP 200; short history returned HTTP 400; text value returned HTTP 422 |
| Monitoring report | `python -m src.monitoring.monitor` | OK: all 8 signals OK (MASE and coverage show "no actuals yet", as expected) |
| Tests and style | `pytest -q` and `ruff check .` | OK: 38 passed, 1 library warning; All checks passed! |

Retraining from scratch gave the same E2 selection score as the original run (1.304 after
rounding), so the pipeline also reproduced on macOS. Small differences are possible across
hardware and TensorFlow versions: the macOS test scores differ from the Windows ones in the third
decimal, and the macOS run calibrated a forecast-shift limit of 0.133 instead of 0.128.

Both runs were made before the automatic fetch and the monthly job were added, so they show 38
tests; the current suite has 41 (section 8). CI runs the tests, Ruff and the Docker build on
Linux (Python 3.11) on every push.

## 10. Limitations and known issues

* **ETS is hard to beat.** The network beats seasonal naive and naive clearly, but a per-series
  ETS model is slightly better overall and clearly better in the 2025 tariff months. This
  matches the literature (Dubovik et al., 2022).
* **Repeat runs differ a little.** Neural-network training is not bit-for-bit reproducible
  across machines (E2 versus E6 swapped places between two machines). Seeds are fixed and the
  results are reported with their spread.
* **The error-alert design was changed once after seeing the first replay.** The first version
  (one level, two months in a row) raised no alarm in 2025. The final version has a one-month
  warning level and a sustained level, both from calm validation months only, but the reason for
  the change was seen in the replay.
* **The sustained error alert did not fire in the replay**, so the triggered retraining policy
  never retrained, and early-warning signals (drift, forecast shift) were late or silent. The
  shock was flagged only by the one-month error warning, after the first bad month.
* **The replay uses corrected numbers**, as noted in section 4.
* **Trust status:** only a few red forecasts exist, so nothing is claimed about red.
* The balance-of-payments basis is used because customs-basis values are missing for recent
  months.
* **The automatic fetch depends on Statistics Canada's file format.** It finds the columns and
  labels by name and stops, changing nothing, if they are not as expected; a change of format
  would need a code update. The starting snapshot was downloaded by hand.
* **The monthly task runs on one laptop.** It runs only if that computer is on (a missed run
  starts when it is back on), and it is removed after the course. A real deployment would run it
  on a server.
* The website has no login and the data-update and replay features change files and use the
  computer's CPU, so it is meant for the author's computer or a short, private demo.
* Adding months does not retrain the model; until retraining, forecasts use the model trained on
  data before 2024.
* The API can only see one series, so it applies the series-level trust rule; the batch job also
  applies the portfolio-level rules.

## 11. Acknowledgements and AI use

* **Libraries:** TensorFlow/Keras, pandas, NumPy, scikit-learn, statsmodels (ETS), FastAPI,
  Uvicorn, pytest, Ruff, Docker.
* **Data:** Statistics Canada Table 12-10-0163-01, used under the Statistics Canada Open Licence.
* **Literature:** the studies cited in the project proposal.
* **AI use:** the project idea, the proposal and the project build guide (the step-by-step plan
  written by the authors for this project) are the authors' own; the deliverables follow the
  course project brief from the professor. Most of the code was drafted with the assistance of
  Claude (Anthropic), working from the authors' proposal and build guide: the pipeline, the monitoring and replay scripts, the tests, the web page, the
  data-update and automatic-fetch steps, the monthly job and its scheduling scripts, the Dockerfile
  and the CI workflow. Claude also drafted the architecture diagram and parts of this README, and
  helped diagnose and fix the problems found in the reproducibility checks. The authors downloaded
  the data, ran the full pipeline on their own computers (Windows, including Docker, and macOS),
  chose the final design and the monitoring thresholds, checked that the reported results match
  the outputs, and reviewed and edited all text.



