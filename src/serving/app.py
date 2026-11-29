"""make serve: small REST API around the same Predictor as the batch job.

uvicorn src.serving.app:app --port 8000        then open http://localhost:8000/docs
"""

import csv
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.data.update import UpdateError, add_update
from src.serving import replay_jobs
from src.serving.predictor import ContractError, Predictor

API_LOG = Path(os.getenv("API_LOG", "reports/monitoring/api_log.csv"))
PAGE = Path(__file__).parent / "static" / "index.html"
DATA = Path(os.getenv("TRADE_DATA", "data/processed/trade.csv"))
REPORTS = Path(os.getenv("REPORTS_DIR", "reports"))


class MonthValue(BaseModel):
    month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$", examples=["2025-06"])
    value: float


class ReplayRequest(BaseModel):
    start: str
    end: str | None = None
    shock_start: str | None = None
    shock_end: str | None = None
    policies: list[str] = ["none", "scheduled", "triggered"]


class ForecastRequest(BaseModel):
    series_id: str
    history: list[MonthValue] = Field(min_length=1)


_predictor = None


@asynccontextmanager
async def lifespan(app):
    """Load the champion and run one dummy prediction at startup, so the first real request
    is as fast as the rest. If loading fails, /health reports 503 instead of crashing."""
    try:
        get_predictor().warm_up()
    except Exception:
        pass
    yield


app = FastAPI(title="Canadian merchandise trade forecast API", version="1.0", lifespan=lifespan)


def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = Predictor.from_champion(os.getenv("MODELS_DIR", "models"))
    return _predictor


@app.middleware("http")
async def log_every_call(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    API_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not API_LOG.exists()
    with open(API_LOG, "a", newline="") as f:
        writer = csv.writer(f)  # quotes values: series names contain commas
        if new:
            writer.writerow(["time", "path", "status_code", "latency_s"])
        writer.writerow(
            [
                f"{pd.Timestamp.now():%Y-%m-%dT%H:%M:%S}",
                request.url.path,
                response.status_code,
                f"{time.time() - start:.4f}",
            ]
        )
    return response


@app.get("/health")
def health():
    try:
        return {"status": "ok", "model_run_id": get_predictor().run_id}
    except Exception as err:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {err}") from err


@app.get("/model-info")
def model_info():
    p = get_predictor()
    return {
        "model_run_id": p.run_id,
        "horizons": p.horizons,
        "window": p.window,
        "n_series": len(p.series),
        "series": p.series,
        "metrics": p.metrics(),
    }


@app.post("/forecast")
def forecast(request: ForecastRequest):
    p = get_predictor()
    history = pd.DataFrame(
        [{"month": pd.Timestamp(f"{h.month}-01"), "value": h.value} for h in request.history]
    )
    try:
        return p.forecast(request.series_id, history)
    except ContractError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.get("/", include_in_schema=False)
def front_end():
    """The small web page that shows forecasts and results."""
    return FileResponse(PAGE)


@app.get("/history/{series_id}")
def history(series_id: str, months: int = 60):
    """Recent history of one series, for the chart. Needs data/processed/trade.csv."""
    if not DATA.exists():
        raise HTTPException(status_code=404, detail="History file not found on this server")
    df = pd.read_csv(DATA, parse_dates=["date"])
    one = df[df["series_id"] == series_id].sort_values("date").tail(max(1, min(months, 600)))
    if one.empty:
        raise HTTPException(status_code=400, detail=f"Unknown series_id: {series_id}")
    return [
        {"month": d.strftime("%Y-%m"), "value": float(v)}
        for d, v in zip(one["date"], one["value"], strict=True)
    ]


@app.get("/results")
def results():
    """Result tables written by the pipeline, for the results tab. Missing files are skipped."""
    files = {
        "test_by_horizon": "test_by_horizon.csv",
        "test_by_regime": "test_by_regime.csv",
        "test_interval_coverage": "test_interval_coverage.csv",
        "trust_by_status": "trust_by_status.csv",
        "experiments": "experiment_comparison.csv",
        "policies": "monitoring/policy_comparison.csv",
        "monitoring": "monitoring/monitoring_report.csv",
    }
    out = {}
    for key, name in files.items():
        path = REPORTS / name
        if path.exists():
            table = pd.read_csv(path)
            for col in table.select_dtypes("number"):
                table[col] = table[col].round(3)
            table = table.astype(object).where(table.notna(), None)  # NaN is not valid JSON
            out[key] = table.to_dict(orient="records")
    return out


@app.post("/replay", status_code=202)
def start_replay(request: ReplayRequest):
    """Start a replay with dates chosen on the web page (runs in the background)."""
    try:
        replay_jobs.start_job(
            DATA,
            request.start,
            request.end,
            request.shock_start,
            request.shock_end,
            request.policies,
        )
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail="History file not found") from err
    except replay_jobs.ReplayRequestError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    return replay_jobs.status()


@app.get("/replay/status")
def replay_status():
    return replay_jobs.status()


_overview_cache = {}
_SEVERITY = {"red": 0, "amber": 1, "green": 2, None: 3}


@app.get("/overview")
def overview():
    """Every product at a glance: trust status, latest change and the forecast direction.

    Uses the series-level trust rule (the batch job adds portfolio-level rules on top).
    """
    try:
        p = get_predictor()
    except Exception as err:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {err}") from err
    if not DATA.exists():
        raise HTTPException(status_code=404, detail="History file not found on this server")
    key = (p.run_id, DATA.stat().st_mtime)
    if key in _overview_cache:
        return _overview_cache[key]
    df = pd.read_csv(DATA, parse_dates=["date"])
    origin = df["date"].max()
    need = max(p.window + 1, 13)
    items = []
    for sid in p.series:
        one = df[df["series_id"] == sid].sort_values("date").tail(need)
        product, _, flow = sid.rpartition(" | ")
        item = {"series_id": sid, "product": product, "flow": flow, "status": None}
        try:
            hist = pd.DataFrame({"month": one["date"], "value": one["value"]})
            fc = p.forecast(sid, hist)
            values = one["value"].to_numpy()
            latest = float(values[-1])
            trust = fc.get("trust") or {}
            item.update(
                status=trust.get("status"),
                reason=trust.get("reason"),
                z=trust.get("series_z"),
                latest=latest,
                yoy=float(latest / values[-13] - 1) if len(values) >= 13 and values[-13] else None,
                **{
                    f"h{h}_pct": float(fc["forecasts"][f"h{h}"]["value_cad"] / latest - 1)
                    for h in p.horizons
                },
            )
        except ContractError as err:
            item["reason"] = str(err)
        items.append(item)
    items.sort(key=lambda i: (_SEVERITY[i["status"]], -abs(i.get("z") or 0)))
    result = {
        "origin": origin.strftime("%Y-%m"),
        "model_run_id": p.run_id,
        "horizons": p.horizons,
        "items": items,
    }
    _overview_cache.clear()
    _overview_cache[key] = result
    return result


@app.post("/data/update")
async def update_data(request: Request):
    """Add newly published months: the request body is the downloaded CSV file itself."""
    content = await request.body()
    try:
        summary = add_update(content)
    except UpdateError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    _overview_cache.clear()
    return summary
