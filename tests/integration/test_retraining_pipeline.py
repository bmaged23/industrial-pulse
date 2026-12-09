"""Operational retraining pipeline (Airflow steps) on SYNTHETIC data."""

import json
import os
import time

import pandas as pd
import pytest

from industrial_pulse.mlops.gates import GateConfig
from industrial_pulse.mlops.pipeline import (
    STEPS,
    ConcurrentRunError,
    PipelineContext,
    RetrainingPipeline,
    retrain_lock,
    retrain_run_id,
)
from industrial_pulse.registry.bundle import current_release
from industrial_pulse.registry.release import build_release_from_frames
from tests.fixtures.synthetic import synthetic_world

FEATS = {"windows": [5, 10], "stats": ["mean", "slope"], "include_settings": False}
SMALL = {"n_estimators": 40, "num_leaves": 8, "min_child_samples": 5}
RELEASE_CFG = {
    "subsets": ["FD001", "FD002"],
    "seed": 3,
    "min_history": 3,
    "rul": {"train_baseline": True, "features": FEATS, "params": SMALL},
    "anomaly": {"horizon": 15, "features": FEATS, "params": SMALL},
}
PERMISSIVE = GateConfig(
    min_new_improvement=-1e9, max_old_degradation=1e9, max_nasa_regression=1e9, max_recall_drop=1e9
)
IMPOSSIBLE = GateConfig(min_new_improvement=0.999)


@pytest.fixture(scope="module")
def world():
    return synthetic_world()


def _setup(world, tmp_path, gate_cfg, **ctx_over):
    frames, split = world
    by_engine = {k: g for k, g in frames.groupby("engine_key")}
    eng = split["engines"]
    old_pool = [k for k in eng["train"] if k.startswith("FD001")]
    new_pool = [k for k in eng["train"] if k.startswith("FD002")]
    gate = {
        "old": [k for k in eng["validation"] if k.startswith("FD001")],
        "new": [k for k in eng["validation"] if k.startswith("FD002")],
    }

    def rows(keys):
        return pd.concat([by_engine[k] for k in sorted(keys)], ignore_index=True)

    releases = tmp_path / "releases"
    initial = build_release_from_frames(
        RELEASE_CFG,
        {"train": rows(old_pool[:20]), "validation": rows(gate["old"])},
        releases,
        split["split_id"],
        release_id="initial",
        activate=True,
    )
    ctx = PipelineContext(
        releases_dir=releases,
        runs_dir=tmp_path / "runs",
        frames=rows,
        gate_engines=gate,
        protected=set(gate["old"]) | set(gate["new"]) | set(eng["holdout"]),
        release_cfg=RELEASE_CFG,
        split_id=split["split_id"],
        gate_cfg=gate_cfg,
        endpoints={"per_engine": 3, "max_rul": 200, "seed": 1},
        **ctx_over,
    )
    pool = old_pool[:20] + new_pool[:20]
    return RetrainingPipeline(ctx), ctx, pool, initial


def test_full_run_promotes_and_writes_audit_trail(world, tmp_path):
    pipe, ctx, pool, _ = _setup(world, tmp_path, PERMISSIVE)
    result = pipe.run(pool, reason="drift")
    assert result["outcome"] == "promoted"
    run_dir = ctx.runs_dir / result["run_id"]
    assert all((run_dir / f"{s}.done").exists() for s in STEPS)
    assert current_release(ctx.releases_dir) == result["run_id"]
    assert "outcome: **promoted**" in (run_dir / "audit.md").read_text()
    history = json.loads((ctx.releases_dir / "HISTORY.json").read_text())
    assert [h["action"] for h in history] == ["load", "promote"]
    assert not (ctx.runs_dir / "retrain.lock").exists()  # lock released


def test_rejected_candidate_keeps_champion_and_rerun_is_idempotent(world, tmp_path):
    pipe, ctx, pool, _ = _setup(world, tmp_path, IMPOSSIBLE)
    first = pipe.run(pool, reason="periodic")
    assert first["outcome"] == "rejected" and "new_domain_rmse_gain" in first["failed_gates"]
    assert current_release(ctx.releases_dir) == "initial"
    train_file = ctx.runs_dir / first["run_id"] / "train.json"
    stamp = train_file.stat().st_mtime_ns
    time.sleep(0.01)
    second = pipe.run(pool, reason="periodic")  # same champion + same pool => same run, no rebuild
    assert second["run_id"] == first["run_id"] and train_file.stat().st_mtime_ns == stamp
    other = pipe.run(pool[:-1], reason="periodic")
    assert other["run_id"] != first["run_id"]


def test_crash_between_steps_resumes_without_repeating_finished_steps(world, tmp_path, monkeypatch):
    import industrial_pulse.mlops.pipeline as pl

    pipe, ctx, pool, _ = _setup(world, tmp_path, PERMISSIVE)
    real = pl.cohort_metrics
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("worker killed during evaluation")
        return real(*args, **kwargs)

    monkeypatch.setattr(pl, "cohort_metrics", flaky)
    with pytest.raises(RuntimeError, match="worker killed"):
        pipe.run(pool, reason="drift")
    run_id = retrain_run_id("initial", pool)
    run_dir = ctx.runs_dir / run_id
    assert (run_dir / "train.done").exists() and not (run_dir / "gate.done").exists()
    alert = json.loads((ctx.runs_dir / "alerts.jsonl").read_text().splitlines()[-1])
    assert (
        alert["run_id"] == run_id and alert["step"] == "gate" and "worker killed" in alert["error"]
    )
    assert not (ctx.runs_dir / "retrain.lock").exists()  # lock released on failure
    stamp = (run_dir / "train.json").stat().st_mtime_ns

    result = pipe.run(pool, reason="drift")  # resumes at the failed step
    assert result["outcome"] == "promoted" and (run_dir / "train.json").stat().st_mtime_ns == stamp


def test_failed_health_check_is_rolled_back_and_reported(world, tmp_path):
    def corrupt(release_dir):
        (release_dir / "anomaly_model.pkl").write_bytes(b"tampered")

    pipe, ctx, pool, _ = _setup(world, tmp_path, PERMISSIVE, before_health_check=corrupt)
    result = pipe.run(pool, reason="drift")
    assert result["outcome"] == "rolled_back"
    assert current_release(ctx.releases_dir) == "initial"
    history = json.loads((ctx.releases_dir / "HISTORY.json").read_text())
    assert [h["action"] for h in history] == ["load", "promote", "rollback"]


def test_pool_containing_a_protected_engine_is_refused(world, tmp_path):
    pipe, ctx, pool, _ = _setup(world, tmp_path, PERMISSIVE)
    bad = [*pool, sorted(ctx.protected)[0]]
    with pytest.raises(Exception, match="appear in both|gate/evaluation"):
        pipe.run(bad, reason="drift")
    assert "alerts.jsonl" in {p.name for p in ctx.runs_dir.iterdir()}
    assert current_release(ctx.releases_dir) == "initial"


def test_lock_blocks_concurrent_runs_and_stale_locks_expire(tmp_path):
    runs = tmp_path / "runs"
    with (
        retrain_lock(runs, "rt-a"),
        pytest.raises(ConcurrentRunError, match="rt-a"),
        retrain_lock(runs, "rt-b"),
    ):
        pass
    assert not (runs / "retrain.lock").exists()
    runs.mkdir(exist_ok=True)
    stale = runs / "retrain.lock"
    stale.write_text("crashed run")
    old = time.time() - 7200
    os.utime(stale, (old, old))
    with retrain_lock(runs, "rt-c", timeout_s=3600):  # stale lock replaced
        assert "rt-c" in stale.read_text()
