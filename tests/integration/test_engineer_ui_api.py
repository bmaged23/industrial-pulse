"""Engineer UI backend (M12): login, lockout, engine scoping, alert acknowledgement, audit log,
Airflow-driven retraining with approval, and release hot-reload. SQLite + SYNTHETIC release;
the Airflow REST call is replaced by a recorder and the DAG task functions are run directly."""

import shutil

import pytest
import yaml
from fastapi.testclient import TestClient

from industrial_pulse.api import retrain
from industrial_pulse.api.security import create_user, hash_password, verify_password
from industrial_pulse.mlops.gates import GateConfig
from industrial_pulse.registry.bundle import ReleaseWatcher, current_release
from tests.integration.test_processor import _event

PW = "correct-horse-battery"
H = {"X-API-Key": "test-key"}


@pytest.fixture
def env(release, tmp_path, monkeypatch):
    root, path, df = release
    releases = tmp_path / "releases"
    shutil.copytree(path.parent, releases)  # promotions must not touch the shared fixture
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    df.to_parquet(data / "processed" / "FD001_train.parquet")
    shutil.copy(root / "split.json", data / "split.json")
    feats = {"windows": [5, 10], "stats": ["mean", "slope"], "include_settings": False}
    cfg = {
        "subsets": ["FD001"],
        "split_file": "split.json",
        "min_history": 3,
        "rul": {"train_baseline": True, "features": feats, "params": {"n_estimators": 30}},
        "anomaly": {"features": feats, "params": {"n_estimators": 30}, "horizon": 15},
        "alert_policy": {"warning_rul": 30, "critical_rul": 10, "persistence": 2},
    }
    (tmp_path / "release.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("RELEASES_DIR", str(releases))
    monkeypatch.setenv("INDUSTRIAL_PULSE_DATA", str(data))
    monkeypatch.setenv("RELEASE_CONFIG", str(tmp_path / "release.yaml"))
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.delenv("KAFKA_BOOTSTRAP", raising=False)
    calls = []
    monkeypatch.setattr(
        retrain, "trigger_dag", lambda dag_id, conf: calls.append((dag_id, conf)) or "run-1"
    )
    from industrial_pulse.api.app import app, state

    with TestClient(app) as c:
        engines = sorted(df["engine_key"].unique())
        create_user(state.db, "eng1", PW, "Engineer One", [engines[0]])
        create_user(state.db, "boss", PW, "Admin", [], role="admin")
        yield c, state, df, engines, releases, calls


def _login(c, user="eng1", pw=PW):
    r = c.post("/v1/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _feed(c, df, key):
    for _, row in df[df["engine_key"] == key].sort_values("cycle").iterrows():
        assert c.post("/v1/predict", json=_event(row, replay="ui"), headers=H).status_code == 200


def test_password_hash_roundtrip():
    h = hash_password(PW)
    assert h.startswith("scrypt$") and PW not in h
    assert verify_password(PW, h) and not verify_password(PW + "x", h)
    with pytest.raises(ValueError):
        hash_password("short")


def test_login_logout_and_lockout(env):
    c, *_ = env
    bad = c.post("/v1/auth/login", json={"username": "eng1", "password": "wrong-password"})
    assert bad.status_code == 401 and "invalid username or password" in bad.text
    unknown = c.post("/v1/auth/login", json={"username": "nobody", "password": "x"})
    assert unknown.json()["error"]["message"] == bad.json()["error"]["message"]  # no user probing
    h = _login(c)
    me = c.get("/v1/me", headers=h).json()
    assert me["username"] == "eng1" and me["role"] == "engineer"
    assert c.post("/v1/auth/logout", headers=h).status_code == 204
    assert c.get("/v1/me", headers=h).status_code == 401
    assert c.get("/v1/me", headers={"Authorization": "Bearer forged"}).status_code == 401
    for _ in range(5):
        c.post("/v1/auth/login", json={"username": "eng1", "password": "wrong-password"})
    locked = c.post("/v1/auth/login", json={"username": "eng1", "password": PW})
    assert locked.status_code == 401 and "locked" in locked.text


def test_engineer_sees_only_assigned_engines(env):
    c, _, df, engines, *_ = env
    mine, other = engines[0], engines[1]
    _feed(c, df, mine)
    _feed(c, df, other)
    h = _login(c)
    fleet = c.get("/v1/engines", headers=h).json()
    assert [e["engine_key"] for e in fleet["items"]] == [mine]
    assert c.get(f"/v1/engines/{mine}/history", headers=h).status_code == 200
    assert c.get(f"/v1/engines/{other}/history", headers=h).status_code == 404
    alerts = c.get("/v1/alerts", headers=h).json()["items"]
    assert alerts and {a["engine_key"] for a in alerts} == {mine}
    admin = c.get("/v1/engines", headers=_login(c, "boss")).json()
    assert admin["total"] == 2


def test_acknowledge_alert_is_audited(env):
    c, _, df, engines, *_ = env
    _feed(c, df, engines[0])
    _feed(c, df, engines[1])
    h = _login(c)
    alert = c.get("/v1/alerts", headers=h).json()["items"][0]
    assert c.post(f"/v1/alerts/{alert['alert_id']}/ack", json={}, headers=H).status_code == 403
    other = c.get("/v1/alerts", headers=H, params={"engine_key": engines[1]}).json()["items"][0]
    assert c.post(f"/v1/alerts/{other['alert_id']}/ack", json={}, headers=h).status_code == 404
    r = c.post(f"/v1/alerts/{alert['alert_id']}/ack", json={"note": "borescope booked"}, headers=h)
    assert r.json() == {"alert_id": alert["alert_id"], "status": "acknowledged", "changed": True}
    again = c.post(f"/v1/alerts/{alert['alert_id']}/ack", json={}, headers=h).json()
    assert again["changed"] is False
    actions = [a["action"] for a in c.get("/v1/audit", headers=h).json()["items"]]
    assert "alert.ack" in actions and "login" in actions


def test_retraining_runs_in_airflow_and_needs_approval(env, monkeypatch):
    c, state, df, engines, releases, calls = env
    monkeypatch.setattr(  # generous gates: this test is about the flow, not the thresholds
        retrain,
        "GateConfig",
        lambda: GateConfig(
            max_old_degradation=10, max_nasa_regression=10, max_recall_drop=1, max_latency_ratio=1e3
        ),
    )
    h = _login(c)
    assert c.post("/v1/retraining", json={"reason": "x"}, headers=H).status_code == 403
    r = c.post("/v1/retraining", json={"reason": "drift seen on engine 1"}, headers=h)
    assert r.status_code == 202, r.text
    rid = r.json()["request_id"]
    assert calls[-1] == ("ip_engineer_retraining", {"request_id": rid})
    assert c.post("/v1/retraining", json={"reason": "again"}, headers=h).status_code == 409

    champion = current_release(releases)
    assert retrain.build_and_gate(state.db, rid, releases) == "awaiting_approval"  # Airflow task
    req = c.get("/v1/retraining", headers=h).json()["items"][0]
    assert req["status"] == "awaiting_approval" and req["gates"]["passed"] is True
    assert current_release(releases) == champion  # nothing goes live without approval

    d = c.post(f"/v1/retraining/{rid}/decision", json={"decision": "approve"}, headers=h)
    assert d.json()["status"] == "promoting"
    assert calls[-1][0] == "ip_engineer_promotion" and calls[-1][1]["approver"] == "eng1"
    assert retrain.promote(state.db, rid, releases, "eng1", "") == "approved"  # Airflow task
    assert current_release(releases) == req["candidate_release"]
    state.watcher._next = 0.0  # production checks every 10 s; force the check now
    assert c.get("/v1/model", headers=h).json()["release_id"] == req["candidate_release"]
    actions = {a["action"] for a in c.get("/v1/audit", headers=h).json()["items"]}
    assert {"retrain.request", "retrain.approve"} <= actions


def test_failed_gates_keep_the_champion(env, monkeypatch):
    c, state, _, _, releases, _ = env
    monkeypatch.setattr(retrain, "GateConfig", lambda: GateConfig(max_model_mb=0.0))
    h = _login(c)
    rid = c.post("/v1/retraining", json={"reason": "check"}, headers=h).json()["request_id"]
    champion = current_release(releases)
    assert retrain.build_and_gate(state.db, rid, releases) == "rejected"
    req = c.get("/v1/retraining", headers=h).json()["items"][0]
    failed = [g["check"] for g in req["gates"]["gates"] if not g["passed"]]
    assert failed == ["Model size within budget"]
    assert current_release(releases) == champion
    r = c.post(f"/v1/retraining/{rid}/decision", json={"decision": "approve"}, headers=h)
    assert r.status_code == 409


def test_airflow_down_is_reported(env, monkeypatch):
    c, *_ = env

    def down(dag_id, conf):
        raise retrain.AirflowError("Airflow unreachable: ConnectError")

    monkeypatch.setattr(retrain, "trigger_dag", down)
    r = c.post("/v1/retraining", json={"reason": "test"}, headers=_login(c))
    assert r.status_code == 503 and "Airflow unreachable" in r.text
    assert c.get("/v1/retraining", headers=H).json()["items"][0]["status"] == "failed"


def test_release_watcher(release, tmp_path):
    _, path, _ = release
    releases = tmp_path / "r"
    shutil.copytree(path.parent, releases)
    w = ReleaseWatcher(releases, current_release(releases), interval_s=0)
    assert w.check() is None
    (releases / "CURRENT").write_text("does-not-exist")
    assert w.check() is None and w.current_id == "does-not-exist"  # broken release: keep old


def test_gate_judges_on_the_holdout_engines(env, monkeypatch, tmp_path):
    """Both models stop training on the validation engines, so the check uses the hold-out ones."""
    import json

    from industrial_pulse.mlops import lifecycle

    c, state, _, _, releases, _ = env
    seen = []
    real = lifecycle.cohort_metrics

    def spy(bundle, frame, ends, **kw):
        seen.append(set(frame["engine_key"]))
        return real(bundle, frame, ends, **kw)

    monkeypatch.setattr(lifecycle, "cohort_metrics", spy)
    rid = c.post("/v1/retraining", json={"reason": "check"}, headers=_login(c)).json()["request_id"]
    retrain.build_and_gate(state.db, rid, releases)
    split = json.loads((tmp_path / "data" / "split.json").read_text())["engines"]
    assert seen and all(s == set(split["holdout"]) for s in seen)
    h = _login(c)
    req = c.get("/v1/retraining", headers=h).json()["items"][0]
    champion = current_release(releases)
    scores = retrain.saved_scores(releases)  # the Model page shows the comparison's number
    assert set(scores) == {champion, req["candidate_release"]}
    assert scores[champion]["rmse"] == pytest.approx(req["gates"]["champion"]["rmse"])
    assert c.get("/v1/model", headers=h).json()["holdout"] == scores[champion]
