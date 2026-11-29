"""Prediction contract tests for the API (run with a stub model, no TensorFlow needed)."""

import pytest
from fastapi.testclient import TestClient

import src.serving.app as api
from tests.conftest import SERIES


@pytest.fixture
def client(stub_predictor, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_predictor", stub_predictor)
    monkeypatch.setattr(api, "API_LOG", tmp_path / "api_log.csv")
    return TestClient(api.app)


def history(n=24, start_year=2023):
    months = [f"{start_year + (k // 12)}-{k % 12 + 1:02d}" for k in range(n)]
    return [{"month": m, "value": 1_000_000.0 + k} for k, m in enumerate(months)]


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_valid_request_returns_three_horizons(client):
    r = client.post("/forecast", json={"series_id": SERIES[0], "history": history()})
    assert r.status_code == 200
    body = r.json()
    assert set(body["forecasts"]) == {"h1", "h3", "h6"}
    assert body["forecasts"]["h6"]["target_month"] == "2025-06"


@pytest.mark.parametrize(
    "payload, reason",
    [
        ({"series_id": "Unknown | Export", "history": history()}, "Unknown series_id"),
        ({"series_id": SERIES[0], "history": history(5)}, "Need at least"),
        ({"series_id": SERIES[0], "history": history()[:10] + history()[11:]}, "gaps"),
        (
            {
                "series_id": SERIES[0],
                "history": history()[:-1] + [{"month": "2024-12", "value": -1}],
            },
            "zero or positive",
        ),
    ],
)
def test_business_rule_errors_return_400(client, payload, reason):
    r = client.post("/forecast", json=payload)
    assert r.status_code == 400
    assert reason in r.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [
        {"history": history()},  # missing field
        {"series_id": SERIES[0], "history": [{"month": "2025-13", "value": 1}]},  # bad month
        {"series_id": SERIES[0], "history": [{"month": "2025-01", "value": "abc"}]},  # wrong type
    ],
)
def test_schema_errors_return_422(client, payload):
    assert client.post("/forecast", json=payload).status_code == 422


def test_calls_are_logged(client, tmp_path):
    client.get("/health")
    assert (tmp_path / "api_log.csv").exists()
