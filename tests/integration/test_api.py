"""API tests against SQLite and a SYNTHETIC release."""

import json

import pytest
from fastapi.testclient import TestClient

from industrial_pulse.xai.service import Explainer, process_pending
from tests.integration.test_processor import _event


@pytest.fixture
def client(release, tmp_path, monkeypatch):
    _, path, _ = release
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("RELEASES_DIR", str(path.parent))
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.delenv("KAFKA_BOOTSTRAP", raising=False)
    from industrial_pulse.api.app import app

    with TestClient(app) as c:
        yield c


H = {"X-API-Key": "test-key"}


def test_health_ready_and_auth(client):
    assert client.get("/healthz").json() == {"status": "alive"}
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json()["checks"]["model"] == "ok"
    assert client.get("/v1/engines").status_code == 401
    assert "X-Request-ID" in client.get("/healthz").headers


def test_predict_history_alerts_explanation(client, release):
    _, path, df = release
    eng = df[df["engine_key"] == df["engine_key"].iloc[2]].sort_values("cycle")
    last = None
    for _, row in eng.iterrows():
        r = client.post("/v1/predict", json=_event(row, replay="api"), headers=H)
        assert r.status_code == 200, r.text
        last = r.json()
    assert last["status"] == "ok" and last["rul_pred"] >= 0
    dup = client.post("/v1/predict", json=_event(eng.iloc[-1], replay="api"), headers=H).json()
    assert dup["duplicate"] is True and dup["prediction_id"] == last["prediction_id"]

    late = client.post("/v1/predict", json=_event(eng.iloc[3], replay="x"), headers=H)
    assert late.status_code == 409 and "error" in late.json()
    bad = _event(eng.iloc[3])
    bad["sensors"] = [float("nan")] * 21
    body = json.dumps(bad)  # NaN literal: not valid strict JSON, must be rejected
    r = client.post("/v1/predict", content=body, headers={**H, "Content-Type": "application/json"})
    assert r.status_code == 422

    fleet = client.get("/v1/engines", headers=H).json()
    assert fleet["total"] == 1 and fleet["items"][0]["last_cycle"] == eng["cycle"].max()
    hist = client.get(f"/v1/engines/{eng['engine_key'].iloc[0]}/history", headers=H).json()
    assert len(hist["predictions"]) == len(eng)
    assert client.get("/v1/engines/FD001/train/999/history", headers=H).status_code == 404
    alerts = client.get("/v1/alerts", headers=H).json()["items"]
    assert alerts, "synthetic engine run to failure should raise an alert"

    pid = last["prediction_id"]
    first = client.get(f"/v1/predictions/{pid}/explanation", headers=H)
    assert first.status_code == 202 and first.json()["status"] == "pending"
    from industrial_pulse.api.app import state

    assert process_pending(state.db, Explainer(path.parent)) >= 1
    done = client.get(f"/v1/predictions/{pid}/explanation", headers=H).json()
    assert done["status"] == "done"
    recs = done["payload"]["records"]
    assert {"feature_id", "signed_attribution", "abs_share", "output_space"} <= set(recs[0])
    total = recs[0]["baseline"] + sum(r["signed_attribution"] for r in recs)
    assert total == pytest.approx(recs[0]["prediction"], abs=1e-2)


def test_metrics_endpoint(client):
    assert client.get("/metrics").status_code == 200
