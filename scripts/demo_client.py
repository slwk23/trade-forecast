"""Live demo: one valid request and two invalid ones against the running API."""

import json

import httpx
import pandas as pd

API = "http://localhost:8000"
df = pd.read_csv("data/processed/trade.csv", parse_dates=["date"])
series_id = df["series_id"].iloc[0]
window = httpx.get(f"{API}/model-info", timeout=30).json()["window"]
recent = df[df["series_id"] == series_id].sort_values("date").tail(window + 1)
history = [
    {"month": d.strftime("%Y-%m"), "value": float(v)}
    for d, v in zip(recent["date"], recent["value"], strict=True)
]


def show(title, payload):
    r = httpx.post(f"{API}/forecast", json=payload, timeout=30)
    print(f"\n=== {title}: HTTP {r.status_code} ===")
    print(json.dumps(r.json(), indent=2))  # a valid answer has intervals and a trust status


print(httpx.get(f"{API}/health").json())
show("Valid request", {"series_id": series_id, "history": history})
show("Invalid: history too short", {"series_id": series_id, "history": history[-5:]})
show(
    "Invalid: value is text",
    {"series_id": series_id, "history": [{"month": "2025-01", "value": "abc"}]},
)
