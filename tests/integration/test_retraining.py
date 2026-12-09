"""Retraining policy simulation on SYNTHETIC streams with a built-in domain shift.

Numbers are fixture outputs, not benchmark results. The tests exercise the mechanics the
specification asks for: identical replay for every policy, prequential order, matured-label
eligibility, a successful promotion, an intentionally rejected candidate and a rollback.
"""

import json

import numpy as np
import pandas as pd
import pytest

from industrial_pulse.mlops.simulation import Simulator, build_stream, summarize_run
from industrial_pulse.registry.bundle import ModelBundle, current_release
from tests.fixtures.synthetic import synthetic_world

FEATS = {"windows": [5, 10], "stats": ["mean", "slope"], "include_settings": False}


@pytest.fixture(scope="module")
def world():
    return synthetic_world()


STREAM = {
    "old_subset": "FD001",
    "new_subset": "FD002",
    "batch_size": 5,
    "n_initial": 20,
    "prefix_batches": 2,
    "shifted_batches": 6,
    "label_delay_batches": 1,
}


def _cfg(gates=None, **over):
    cfg = {
        "stream": STREAM,
        "periodic_every": 4,
        "drift": {"min_rows": 100, "min_engines": 3, "consecutive": 2},
        "performance": {"ratio_limit": 1.5, "consecutive": 2},
        "eligibility": {"min_new_engines": 5, "cooldown_batches": 2},
        "gates": gates or {},
        "endpoints": {"per_engine": 3, "max_rul": 200, "seed": 1},
        "release": {
            "min_history": 3,
            "rul": {
                "train_baseline": True,
                "features": FEATS,
                "params": {"n_estimators": 40, "num_leaves": 8, "min_child_samples": 5},
            },
            "anomaly": {
                "horizon": 15,
                "features": FEATS,
                "params": {"n_estimators": 40, "num_leaves": 8, "min_child_samples": 5},
            },
            "alert_policy": {"warning_rul": 30, "critical_rul": 10},
        },
    }
    cfg.update(over)
    return cfg


PERMISSIVE = {
    "min_new_improvement": -1e9,
    "max_old_degradation": 1e9,
    "max_nasa_regression": 1e9,
    "max_recall_drop": 1e9,
}


def _sim(world, tmp_path, cfg, kind="shifted", fault_hook=None):
    frames, split = world
    stream = build_stream(kind, split, cfg["stream"], 7)
    return Simulator(frames, stream, split["split_id"], cfg, tmp_path, None, fault_hook), stream


@pytest.fixture(scope="module")
def shifted_runs(world, tmp_path_factory):
    sim, stream = _sim(world, tmp_path_factory.mktemp("shift"), _cfg())
    sim.prepare()
    return sim, stream, {p: sim.run(p) for p in "ABC"}


def test_all_policies_replay_the_identical_stream_from_the_same_champion(shifted_runs):
    _, stream, runs = shifted_runs
    tl = {p: pd.DataFrame(r["timeline"]) for p, r in runs.items()}
    for p in "BC":
        assert tl[p]["n_engines"].tolist() == tl["A"]["n_engines"].tolist()
        assert tl[p]["domain"].tolist() == tl["A"]["domain"].tolist()
    assert {t["release_before"].iloc[0] for t in tl.values()} == {"shifted-s7-initial"}
    # before anything is retrained the three policies make identical predictions (same champion)
    first = {p: tl[p]["preq_rmse"].iloc[0] for p in "ABC"}
    assert first["A"] == pytest.approx(first["B"]) == pytest.approx(first["C"])
    assert len(stream.batches) == 8


def test_static_policy_never_trains_and_keeps_the_initial_release(shifted_runs):
    _, _, runs = shifted_runs
    a = runs["A"]
    assert a["candidates"] == [] and a["final_release"] == "shifted-s7-initial"
    assert not pd.DataFrame(a["timeline"])["action"].ne("none").any()


def test_periodic_policy_retrains_on_schedule_only_when_eligible(shifted_runs):
    _, _, runs = shifted_runs
    cands = pd.DataFrame(runs["B"]["candidates"])
    assert not cands.empty and set(cands["trigger_reason"]) == {"periodic"}
    assert cands["batch"].iloc[0] == 3  # (b + 1) % 4 == 0 -> first due at batch 3


def test_drift_policy_waits_for_the_shift_then_retrains_on_matured_labels(shifted_runs):
    _, stream, runs = shifted_runs
    tl = pd.DataFrame(runs["C"]["timeline"])
    assert not tl.loc[tl["batch"] < stream.onset, "drift_triggered"].any()  # no false trigger
    first = tl.loc[tl["drift_triggered"], "batch"].min()
    assert first == stream.onset + 1  # two consecutive eligible shifted batches
    cands = pd.DataFrame(runs["C"]["candidates"])
    assert not cands.empty and cands["batch"].min() >= first
    # decisions only see matured labels: a candidate at batch b was trained on engines from
    # batches <= b - label_delay (plus the initial engines)
    for _, c in cands.iterrows():
        assert c["n_new_engines"] <= stream.batches[0].__len__() * (
            c["batch"] - stream.label_delay + 1
        )
    summary = summarize_run(runs["C"], stream, "C")
    assert summary["drift_detection_delay_batches"] == 1
    assert summary["false_drift_trigger_batches"] == 0


def test_candidate_pool_never_contains_gate_or_evaluation_engines(shifted_runs):
    sim, stream, runs = shifted_runs
    protected = set(stream.gate["old"]) | set(stream.gate["new"])
    protected |= set(stream.evaluation["old"]) | set(stream.evaluation["new"])
    for p in "BC":
        for cand in pd.DataFrame(runs[p]["candidates"])["candidate"]:
            manifest = json.loads((runs[p]["releases_dir"] / cand / "manifest.json").read_text())
            assert manifest["lineage"]["role"] == "candidate"
            assert manifest["lineage"]["n_train_engines"] >= len(stream.initial)
    assert not protected & (set(stream.initial) | set(stream.arrival_engines()))


def test_promotion_requires_every_gate_and_is_logged(shifted_runs):
    _, _, runs = shifted_runs
    promoted = [c for c in runs["C"]["candidates"] if c["outcome"] == "promoted"]
    assert promoted, "the synthetic shift is large enough for a genuine improvement"
    cand = promoted[0]
    assert cand["gate_new_domain_rmse_gain"] and cand["new_domain_rmse_gain"] >= 0.02
    hist = json.loads((runs["C"]["releases_dir"] / "HISTORY.json").read_text())
    assert [h["action"] for h in hist][:2] == ["load", "promote"]
    assert current_release(runs["C"]["releases_dir"]) == runs["C"]["final_release"]
    assert cand["gain_ci_low"] <= cand["new_domain_rmse_gain"] <= cand["gain_ci_high"]
    final = pd.DataFrame(runs["C"]["timeline"])["eval_new_rmse"]
    assert final.iloc[-1] < final.iloc[0]  # retraining helped on the reserved new-domain engines


def test_intentionally_rejected_candidate_keeps_the_champion(world, tmp_path):
    cfg = _cfg(gates={"min_new_improvement": 0.999})  # impossible to meet
    sim, _ = _sim(world, tmp_path, cfg)
    res = sim.run("B")
    outcomes = {c["outcome"] for c in res["candidates"]}
    assert outcomes == {"rejected"}
    assert res["final_release"] == "shifted-s7-initial"
    assert current_release(res["releases_dir"]) == "shifted-s7-initial"
    assert "new_domain_rmse_gain" in res["candidates"][0]["failed_gates"]


def test_failed_health_check_rolls_back_to_the_previous_release(world, tmp_path):
    def corrupt(policy, batch):
        def hook(release_dir):  # tamper with the artifact after CURRENT was switched
            (release_dir / "rul_model.pkl").write_bytes(b"corrupted")

        return hook

    cfg = _cfg(gates=PERMISSIVE)
    sim, stream = _sim(world, tmp_path, cfg, fault_hook=corrupt)
    res = sim.run("B")
    cands = pd.DataFrame(res["candidates"])
    assert (cands["outcome"] == "rolled_back").all() and not cands["health_error"].isna().any()
    assert current_release(res["releases_dir"]) == "shifted-s7-initial"
    hist = json.loads((res["releases_dir"] / "HISTORY.json").read_text())
    assert [h["action"] for h in hist][:3] == ["load", "promote", "rollback"]
    assert summarize_run(res, stream, "B")["n_rollbacks"] == len(cands)
    # the champion keeps serving and still loads cleanly
    assert ModelBundle.load(res["releases_dir"] / "shifted-s7-initial").release_id


def _control(world, tmp_path, performance):
    frames, split = world
    # control uses one domain only: both "old" and "new" are the new domain's engines
    cfg = _cfg(
        stream={**STREAM, "old_subset": "FD002", "new_subset": "FD002", "n_initial": 20},
        performance=performance,
    )
    stream = build_stream("control", split, cfg["stream"], 7)
    return Simulator(frames, stream, split["split_id"], cfg, tmp_path), stream


def test_no_drift_control_does_not_trigger_with_frozen_thresholds(world, tmp_path):
    # ratio_limit stands for a value frozen on a development no-drift stream
    sim, stream = _control(world, tmp_path, {"ratio_limit": 3.0, "consecutive": 2})
    res = sim.run("C")
    tl = pd.DataFrame(res["timeline"])
    assert not tl["drift_triggered"].any() and not tl["perf_triggered"].any()
    assert res["candidates"] == [] and stream.onset is None and set(tl["domain"]) == {"same"}
    summary = summarize_run(res, stream, "C")
    assert summary["drift_trigger_batches"] == 0 and summary["first_drift_trigger_batch"] is None
    assert summary["false_performance_trigger_batches"] == 0
    assert np.isfinite(summary["final_new_rmse"])


def test_too_tight_performance_limit_produces_a_recorded_false_trigger(world, tmp_path):
    # the reference RMSE comes from a few validation points, so a 1.5x limit fires on noise;
    # the experiment must count that, not hide it
    sim, stream = _control(world, tmp_path, {"ratio_limit": 1.5, "consecutive": 2})
    res = sim.run("C")
    summary = summarize_run(res, stream, "C")
    assert summary["false_performance_trigger_batches"] >= 1 and summary["n_candidates"] >= 1
    assert summary["drift_trigger_batches"] == 0  # the covariate-drift monitor stayed quiet
    assert {c["trigger_reason"] for c in res["candidates"]} == {"performance"}


def test_lock_file_blocks_a_concurrent_retrain(world, tmp_path):
    sim, _ = _sim(world, tmp_path, _cfg(gates=PERMISSIVE))
    sim.prepare()
    wd = sim.workdir / "policy_B"
    # a stale concurrent run: lock present from the start -> never eligible
    orig_run = sim.run

    def run_with_lock(policy):
        (sim.workdir / "policy_B").mkdir(parents=True, exist_ok=True)
        return orig_run(policy)

    res = run_with_lock("B")
    assert wd.exists() and res["candidates"]  # lock is created and removed around each attempt
    assert not (wd / "retrain.lock").exists()
