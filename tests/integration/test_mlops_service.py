"""Monitor + retraining service on SYNTHETIC data (the code path the Airflow DAGs call)."""

import json
import pickle

import pandas as pd
import pytest

from industrial_pulse.mlops import dag_steps
from industrial_pulse.mlops.pipeline import ConcurrentRunError
from industrial_pulse.mlops.service import (
    Paths,
    init_scenario,
    monitor_step,
    retrain_once,
    run_id_for,
    run_step,
)
from industrial_pulse.registry.bundle import current_release
from tests.fixtures.synthetic import synthetic_world

FEATS = {"windows": [5, 10], "stats": ["mean", "slope"], "include_settings": False}
SMALL = {"n_estimators": 40, "num_leaves": 8, "min_child_samples": 5}
CFG = {
    "split_file": "manifests/split.json",
    "stream": {
        "old_subset": "FD001",
        "new_subset": "FD002",
        "batch_size": 5,
        "n_initial": 20,
        "prefix_batches": 2,
        "shifted_batches": 6,
        "label_delay_batches": 1,
    },
    "drift": {"min_rows": 100, "min_engines": 3, "consecutive": 2},
    "performance": {"ratio_limit": 3.0, "consecutive": 2},
    "eligibility": {"min_new_engines": 5, "cooldown_batches": 2},
    "gates": {
        "min_new_improvement": -1e9,
        "max_old_degradation": 1e9,
        "max_nasa_regression": 1e9,
        "max_recall_drop": 1e9,
    },
    "endpoints": {"per_engine": 3, "max_rul": 200, "seed": 1},
    "release": {
        "min_history": 3,
        "rul": {"train_baseline": True, "features": FEATS, "params": SMALL},
        "anomaly": {"horizon": 15, "features": FEATS, "params": SMALL},
    },
}


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("svc-data")
    (root / "processed").mkdir()
    frames, split = synthetic_world()
    for subset, g in frames.groupby("subset"):
        g.to_parquet(root / "processed" / f"{subset}_train.parquet", index=False)
    (root / "manifests").mkdir()
    (root / "manifests" / "split.json").write_text(json.dumps(split))
    return root


def test_monitor_detects_the_shift_then_retrain_promotes_and_resets_state(data_root, tmp_path):
    info = init_scenario(CFG, data_root, tmp_path, "shifted", 7)
    assert info["initial"] == 20 and current_release(Paths(tmp_path).releases) == info["release"]
    records = [monitor_step(CFG, data_root, tmp_path) for _ in range(5)]
    # batches 0-1 are old-domain (no trigger), batch 2 is the first shifted batch
    assert [r["domain"] for r in records[:3]] == ["old", "old", "new"]
    assert not any(r["drift_triggered"] for r in records[:3])
    assert records[3]["drift_triggered"] and records[3]["reason"] == "drift"
    assert records[3]["retrain"] and records[3]["new_labeled"] >= 5
    state = json.loads(Paths(tmp_path).state.read_text())
    assert state["next_batch"] == 5 and state["champion"] == info["release"]

    result = retrain_once(CFG, data_root, tmp_path, reason="drift")
    assert result["outcome"] == "promoted"
    state = json.loads(Paths(tmp_path).state.read_text())
    assert state["champion"] == result["run_id"] == current_release(Paths(tmp_path).releases)
    assert state["drift_streak"] == 0 and state["pending"] is None
    assert state["matured_at_attempt"] == len(state["matured"])
    # right after an attempt the monitor must not immediately ask again (cooldown + no new labels)
    nxt = monitor_step(CFG, data_root, tmp_path)
    assert not nxt["retrain"]


def test_dag_style_steps_share_one_idempotent_run_and_hold_the_lock(data_root, tmp_path):
    init_scenario(CFG, data_root, tmp_path, "shifted", 7)
    for _ in range(4):
        monitor_step(CFG, data_root, tmp_path)
    started = run_step(CFG, data_root, tmp_path, "acquire_lock")
    run_id = started["run_id"]
    assert run_id == run_id_for(tmp_path)
    with pytest.raises(ConcurrentRunError):  # a second DAG run cannot start meanwhile
        run_step(CFG, data_root, tmp_path, "acquire_lock")
    run_step(CFG, data_root, tmp_path, "snapshot", run_id, reason="drift")
    for step in ("validate", "version_data", "train", "gate", "register", "promote"):
        out = run_step(CFG, data_root, tmp_path, step, run_id)
        assert out["run_id"] == run_id
    final = run_step(CFG, data_root, tmp_path, "report", run_id)  # champion changed meanwhile
    assert final["outcome"] == "promoted" and (Paths(tmp_path).runs / run_id / "audit.md").exists()
    assert run_step(CFG, data_root, tmp_path, "release_lock", run_id)["released"]
    assert not (Paths(tmp_path).runs / "retrain.lock").exists()
    with pytest.raises(ValueError, match="unknown retraining step"):
        run_step(CFG, data_root, tmp_path, "format_disk", run_id)


def test_the_dag_tasks_run_every_step_and_return_plain_values(data_root, tmp_path, monkeypatch):
    # What ip_monitor, ip_periodic and ip_retraining run in the application environment, in DAG
    # order, configured only through the environment variables the Airflow container sets.
    # Airflow's own Python reads every result back and has no numpy, so none may refer to it.
    config, base = tmp_path / "policies.yaml", tmp_path / "mlops"
    config.write_text(json.dumps(CFG))  # JSON is YAML
    monkeypatch.setenv("IP_MLOPS_CONFIG", str(config))
    monkeypatch.setenv("INDUSTRIAL_PULSE_DATA", str(data_root))
    monkeypatch.setenv("IP_MLOPS_DIR", str(base))
    init_scenario(CFG, data_root, base, "shifted", 7)

    def readable(result):
        blob = pickle.dumps(result)
        assert b"numpy" not in blob and b"pathlib" not in blob, result
        return result

    decisions = [readable(dag_steps.monitor()) for _ in range(4)]
    assert decisions[3]["retrain"] and decisions[3]["reason"] == "drift"
    assert readable(dag_steps.periodic())["retrain"]  # enough new labels, no run holds the lock

    run_id = readable(dag_steps.step("acquire_lock"))["run_id"]
    assert run_id == run_id_for(base)
    assert not dag_steps.periodic()["retrain"]  # a run holds the lock
    snap = readable(dag_steps.step("snapshot", run_id, "drift"))
    assert snap["run_id"] == run_id and "pool" not in snap
    for name in ("validate", "version_data", "train", "gate", "register", "promote"):
        assert readable(dag_steps.step(name, run_id))["run_id"] == run_id
    assert readable(dag_steps.step("report", run_id))["outcome"] == "promoted"
    readable(dag_steps.step("release_lock", run_id))
    assert not (Paths(base).runs / "retrain.lock").exists()
    assert current_release(Paths(base).releases) == run_id


def test_init_refuses_to_overwrite_an_operating_scenario(data_root, tmp_path):
    init_scenario(CFG, data_root, tmp_path, "shifted", 7)
    with pytest.raises(FileExistsError):
        init_scenario(CFG, data_root, tmp_path, "shifted", 7)
    log = pd.read_json(Paths(tmp_path).log, lines=True) if Paths(tmp_path).log.exists() else []
    assert len(log) == 0
