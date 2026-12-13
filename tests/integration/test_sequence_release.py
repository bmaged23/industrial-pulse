"""Transformer (sequence) releases: packaging, integrity, exact live/offline parity, input
snapshot, Integrated-Gradients explanations, serving through the API/console and retraining.
SYNTHETIC data and a tiny model: these test the plumbing, never accuracy."""

import json
import shutil

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from industrial_pulse.api import retrain
from industrial_pulse.mlops.gates import GateConfig
from industrial_pulse.mlops.lifecycle import smoke_test
from industrial_pulse.registry.bundle import BundleError, ModelBundle, current_release
from industrial_pulse.xai.service import Explainer
from tests.conftest import FEATS, SEQ_RUL
from tests.integration.test_processor import _event

PW = "correct-horse-battery"


def test_manifest_and_weights_only_checkpoint(sequence_release):
    _, path, _ = sequence_release
    m = json.loads((path / "manifest.json").read_text())
    assert m["rul"]["input"] == "window" and m["rul"]["family"] == "transformer"
    assert m["rul"]["window"] == 10 and m["rul"]["n_parameters"] > 0
    assert m["rul"]["kind"] == "sequence_trained_at_build_fixed_params"
    assert m["artifacts"]["rul_model"]["file"] == "rul_model.pt"
    b = ModelBundle.load(path)
    assert b.rul_input == "window" and b.rul_model.channels == b.rul_pipe.sensors_
    assert b.history_needed == max(10, max(FEATS["windows"]) + 1)


def test_tampered_weights_are_refused(sequence_release, tmp_path):
    _, path, _ = sequence_release
    bad = tmp_path / "bad"
    shutil.copytree(path, bad)
    with (bad / "rul_model.pt").open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(BundleError, match="Checksum"):
        ModelBundle.load(bad)


def test_live_and_offline_predictions_are_identical(sequence_release):
    _, path, df = sequence_release
    b = ModelBundle.load(path)
    res = smoke_test(b, df, n_engines=3, steps=6)
    assert res["ok"] and res["max_abs_diff"] == 0.0, res


def test_warmup_and_snapshot_is_the_model_input(sequence_release):
    _, path, df = sequence_release
    b = ModelBundle.load(path)
    eng = df[df["engine_key"] == df["engine_key"].iloc[0]].sort_values("cycle")
    assert b.predict_history(eng.iloc[:2])["status"] == "warmup"
    out = b.predict_history(eng.iloc[:4])  # shorter than the window: left-padded + mask
    snap = out["snapshot"]
    assert out["status"] == "ok" and len(snap["window"]) == 10
    assert snap["mask"] == [False] * 6 + [True] * 4
    X = np.asarray([snap["window"]], np.float32)
    M = np.asarray([snap["mask"]], bool)
    assert b.rul_model.predict_windows(X, M)[0] == out["rul_pred"]


def test_integrated_gradients_explanation_adds_up(sequence_release):
    _, path, df = sequence_release
    b = ModelBundle.load(path)
    eng = df[df["engine_key"] == df["engine_key"].iloc[0]].sort_values("cycle")
    pred = b.predict_history(eng)
    recs = Explainer(path.parent).explain(
        {
            "release_id": path.name,
            "engine_key": "e",
            "cycle": int(eng["cycle"].iloc[-1]),
            "rul_model_version": "v",
            "feature_snapshot": pred["snapshot"],
        }
    )
    assert {r["attribution_method"] for r in recs} == {"integrated_gradients"}
    assert len(recs) == len(b.rul_model.channels)
    assert all(r["feature_id"].endswith("__window10") for r in recs)
    total = sum(r["signed_attribution"] for r in recs)
    assert abs(total - (recs[0]["prediction"] - recs[0]["baseline"])) < 0.5


@pytest.fixture
def seq_env(sequence_release, tmp_path, monkeypatch):
    root, path, df = sequence_release
    releases = tmp_path / "releases"
    shutil.copytree(path.parent, releases)
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    df.to_parquet(data / "processed" / "FD001_train.parquet")
    shutil.copy(root / "split.json", data / "split.json")
    cfg = {
        "subsets": ["FD001"],
        "split_file": "split.json",
        "min_history": 3,
        "rul": SEQ_RUL,
        "anomaly": {"features": FEATS, "params": {"n_estimators": 30}, "horizon": 15},
        "alert_policy": {"warning_rul": 30, "critical_rul": 10, "persistence": 2},
    }
    (tmp_path / "release.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("RELEASES_DIR", str(releases))
    monkeypatch.setenv("INDUSTRIAL_PULSE_DATA", str(data))
    monkeypatch.setenv("RELEASE_CONFIG", str(tmp_path / "release.yaml"))
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("COOKIE_SECURE", "0")
    monkeypatch.delenv("KAFKA_BOOTSTRAP", raising=False)
    calls = []
    monkeypatch.setattr(
        retrain, "trigger_dag", lambda dag_id, conf: calls.append((dag_id, conf)) or "run-1"
    )
    from industrial_pulse.api.app import app, state
    from industrial_pulse.api.security import create_user

    with TestClient(app) as c:
        engines = sorted(df["engine_key"].unique())
        create_user(state.db, "eng1", PW, "Engineer One", [engines[0]])
        yield c, state, df, engines, releases, calls


def test_transformer_serves_and_explains_through_the_console(seq_env):
    import re

    c, state, df, engines, releases, _ = seq_env
    eng = df[df["engine_key"] == engines[0]].sort_values("cycle")
    for _, row in eng.iterrows():
        r = c.post("/v1/predict", json=_event(row, "seq"), headers={"X-API-Key": "test-key"})
        assert r.status_code == 200, r.text
    r = c.post("/ui/login", data={"username": "eng1", "password": PW}, follow_redirects=False)
    assert r.status_code == 303
    model = c.get("/ui/model").text
    assert "Transformer" in model and "10-cycle window" in model
    page = c.get(f"/ui/engines/{engines[0]}").text
    pid = re.search(r'/ui/partials/explanation/([^"]+)"', page).group(1)
    assert "Computing" in c.get(f"/ui/partials/explanation/{pid}").text  # queued
    from industrial_pulse.xai.service import process_pending

    assert process_pending(state.db, Explainer(releases)) >= 1  # + any raised by alerts
    frag = c.get(f"/ui/partials/explanation/{pid}").text
    assert "healthy reference engine" in frag and "Integrated Gradients" in frag
    assert "last 10 cycles" in frag


def test_transformer_retraining_candidate_is_gated(seq_env, monkeypatch):
    c, state, _, _, releases, _ = seq_env
    monkeypatch.setattr(
        retrain,
        "GateConfig",
        lambda: GateConfig(
            max_old_degradation=10, max_nasa_regression=10, max_recall_drop=1, max_latency_ratio=1e3
        ),
    )
    from sqlalchemy import insert

    from industrial_pulse.storage import schema as t

    with state.db.begin() as conn:
        conn.execute(
            insert(t.retrain_requests).values(
                request_id="rq-seq", requested_by="eng1", reason="x", status="queued"
            )
        )
    seen: list[tuple] = []
    record = retrain._progress
    monkeypatch.setattr(retrain, "_progress", lambda *a: (seen.append(a[2:]), record(*a)))
    assert retrain.build_and_gate(state.db, "rq-seq", releases) == "awaiting_approval"
    # the console's progress bar: read data, learn round by round, test; never backwards
    assert [s[0] for s in seen][0] == 1 and seen[-1][:2] == (3, 90)
    assert any(s[0] == 2 and "round 1 of at most" in str(s[2:]) for s in seen)
    assert [s[1] for s in seen] == sorted(s[1] for s in seen)
    req = retrain.get_request(state.db, "rq-seq")
    gates = {g["check"]: g for g in req["gates"]["gates"]}
    assert gates["Live and offline predictions match"]["passed"]
    cand = ModelBundle.load(releases / req["candidate_release"])
    assert cand.rul_input == "window" and current_release(releases) != cand.release_id
