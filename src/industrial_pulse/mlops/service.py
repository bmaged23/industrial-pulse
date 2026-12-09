"""Operational layer for the monitor and retraining DAGs (and the `mlops` CLI).

State lives in JSON files under one base directory so every Airflow task, CLI call and test sees
the same facts:

    scenario.json   ordered arrival batches, gate/evaluation cohorts (reproducible manifest)
    state.json      next batch, matured engines, drift/performance streaks, pending trigger,
                    last attempt, champion and the engines it was trained on
    monitor.jsonl   one decision record per monitored batch
    releases/       immutable releases + CURRENT + HISTORY.json
    runs/           one directory per retraining run (step outputs, markers, audit.md)

The monitor applies the same rules as policy C of the experiment: drift (or matured-label
performance) triggers an INVESTIGATION; a retrain is requested only when enough newly labelled
complete engines exist, the cooldown elapsed and no run holds the lock. Training itself runs in
the retraining DAG, never in an HTTP handler.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from industrial_pulse.data.prepare import load_processed
from industrial_pulse.data.splits import load_split
from industrial_pulse.evaluation.endpoints import sample_endpoints
from industrial_pulse.evaluation.metrics import regression_report
from industrial_pulse.mlops.gates import GateConfig
from industrial_pulse.mlops.pipeline import (
    PipelineContext,
    RetrainingPipeline,
    acquire_lock,
    release_lock,
    retrain_run_id,
)
from industrial_pulse.mlops.simulation import build_stream, stream_manifest
from industrial_pulse.monitoring.drift import DriftConfig, DriftMonitor
from industrial_pulse.registry.bundle import ModelBundle, current_release
from industrial_pulse.registry.release import build_release_from_frames
from industrial_pulse.utils.runinfo import utc_now, write_json


class Paths:
    def __init__(self, base: Path) -> None:
        self.base = Path(base)
        self.scenario = self.base / "scenario.json"
        self.state = self.base / "state.json"
        self.log = self.base / "monitor.jsonl"
        self.releases = self.base / "releases"
        self.runs = self.base / "runs"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


class Scenario:
    """Loads processed trajectories lazily and exposes engine-key -> rows."""

    def __init__(self, cfg: dict[str, Any], data_root: Path, base: Path) -> None:
        self.cfg, self.data_root, self.paths = cfg, Path(data_root), Paths(base)
        s = cfg["stream"]
        self._frames = load_processed(
            self.data_root, sorted({s["old_subset"], s["new_subset"]}), "train"
        )
        self._by = {k: g for k, g in self._frames.groupby("engine_key", sort=True)}

    def rows(self, keys: list[str]) -> pd.DataFrame:
        return pd.concat([self._by[k] for k in sorted(keys)], ignore_index=True)

    def data_files(self) -> list[Path]:
        s = self.cfg["stream"]
        return [
            self.data_root / "processed" / f"{sub}_train.parquet"
            for sub in sorted({s["old_subset"], s["new_subset"]})
        ]


# --------------------------------------------------------------------------- init
def init_scenario(
    cfg: dict[str, Any], data_root: Path, base: Path, kind: str = "shifted", seed: int = 42
) -> dict[str, Any]:
    """Create the arrival manifest, train the initial champion and write the initial state."""
    paths = Paths(base)
    if paths.state.exists():
        raise FileExistsError(f"{paths.state} exists; refusing to overwrite an operating scenario")
    paths.base.mkdir(parents=True, exist_ok=True)
    split = load_split(Path(data_root) / cfg["split_file"])
    stream = build_stream(kind, split, cfg["stream"], seed)
    sc = Scenario(cfg, data_root, base)
    release_cfg = {
        **cfg["release"],
        "subsets": sorted({stream.old_subset, stream.new_subset}),
        "seed": seed,
    }
    release_id = f"{kind}-s{seed}-initial"
    build_release_from_frames(
        release_cfg,
        {"train": sc.rows(stream.initial), "validation": sc.rows(stream.gate["old"])},
        paths.releases,
        split["split_id"],
        release_id=release_id,
        extra_fields={"lineage": {"role": "initial_champion", "stream": kind, "seed": seed}},
        activate=True,
    )
    write_json(paths.scenario, {**stream_manifest(stream), "split_id": split["split_id"]})
    state = {
        "kind": kind,
        "seed": seed,
        "next_batch": 0,
        "champion": release_id,
        "champion_train_engines": list(stream.initial),
        "matured": [],
        "drift_streak": 0,
        "perf_streak": 0,
        "pending": None,
        "last_attempt_batch": None,
        "matured_at_attempt": 0,
        "preq": {},
        "created_at": utc_now(),
    }
    write_json(paths.state, state)
    return {"release": release_id, "batches": len(stream.batches), "initial": len(stream.initial)}


# --------------------------------------------------------------------------- monitor
def monitor_step(cfg: dict[str, Any], data_root: Path, base: Path) -> dict[str, Any]:
    """Process the next arrival batch: prequential score, drift, matured-label performance,
    eligibility. Returns the decision; `retrain` is True only when a run should be started."""
    paths = Paths(base)
    sc, state, scn = Scenario(cfg, data_root, base), _read(paths.state), _read(paths.scenario)
    b = int(state["next_batch"])
    if b >= len(scn["batches"]):
        return {"done": True, "batch": b, "retrain": False}
    batch = scn["batches"][b]["engines"]
    delay = int(scn["label_delay_batches"])
    champion = ModelBundle.load(paths.releases / (current_release(paths.releases) or ""))
    ep_cfg = {"per_engine": 5, "max_rul": 200, "seed": 42, **cfg.get("endpoints", {})}

    # 1. prequential prediction with the deployed release, before anything is learned from it
    frame = sc.rows(batch)
    endpoints = sample_endpoints(
        frame, ep_cfg["per_engine"], ep_cfg["max_rul"], seed=ep_cfg["seed"] + b
    )
    pred = champion.predict_frame(frame)[["engine_key", "cycle", "rul_pred"]]
    joined = endpoints.merge(frame[["engine_key", "cycle", "rul"]], on=["engine_key", "cycle"])
    joined = joined.merge(pred, on=["engine_key", "cycle"])
    rmse = regression_report(joined["rul"], joined["rul_pred"])["rmse"]
    ref = float(champion.manifest["rul"]["validation"]["rmse"])
    state["preq"][str(b)] = {"rmse": rmse, "ref_rmse": ref, "release": champion.release_id}

    # 2. drift on unlabelled inputs against the deployed release's training reference
    monitor = DriftMonitor(DriftConfig.from_dict(cfg.get("drift"))).fit(
        sc.rows(state["champion_train_engines"])
    )
    monitor.streak_ = int(state["drift_streak"])
    drift = monitor.evaluate(frame)
    state["drift_streak"] = monitor.streak_

    # 3. maturing labels and matured-error performance
    perf_cfg = {"ratio_limit": 1.5, "consecutive": 2, **cfg.get("performance", {})}
    ratio = None
    m = b - delay
    if m >= 0:
        state["matured"] = sorted(set(state["matured"]) | set(scn["batches"][m]["engines"]))
        done = state["preq"][str(m)]
        ratio = done["rmse"] / done["ref_rmse"]
        state["perf_streak"] = state["perf_streak"] + 1 if ratio > perf_cfg["ratio_limit"] else 0
    perf_trigger = state["perf_streak"] >= int(perf_cfg["consecutive"])

    # 4. due? eligible?
    reason = state["pending"] or (
        "drift" if drift["triggered"] else "performance" if perf_trigger else None
    )
    elig_cfg = {"min_new_engines": 10, "cooldown_batches": 2, **cfg.get("eligibility", {})}
    new_labeled = len(state["matured"]) - int(state["matured_at_attempt"])
    last = state["last_attempt_batch"]
    cooldown_ok = last is None or b - last >= int(elig_cfg["cooldown_batches"])
    unlocked = not (paths.runs / "retrain.lock").exists()
    eligible = new_labeled >= int(elig_cfg["min_new_engines"]) and cooldown_ok and unlocked
    retrain = bool(reason) and eligible
    state["pending"] = reason if reason and not eligible else None
    record = {
        "at": utc_now(),
        "batch": b,
        "domain": scn["batches"][b]["domain"],
        "release": champion.release_id,
        "prequential_rmse": rmse,
        "drift_eligible": drift["eligible"],
        "drift_share": drift["drift_share"],
        "drift_streak": drift["streak"],
        "drift_triggered": drift["triggered"],
        "perf_ratio": ratio,
        "perf_triggered": perf_trigger,
        "new_labeled": new_labeled,
        "reason": reason,
        "eligible": eligible,
        "retrain": retrain,
        "pending": state["pending"],
    }
    state["next_batch"] = b + 1
    write_json(paths.state, state)
    with paths.log.open("a") as fh:
        fh.write(json.dumps(record, default=float) + "\n")
    return record


def periodic_check(cfg: dict[str, Any], base: Path) -> dict[str, Any]:
    """Policy B: the schedule fired; retrain only if the same eligibility rules pass."""
    paths = Paths(base)
    state = _read(paths.state)
    elig = {"min_new_engines": 10, "cooldown_batches": 2, **cfg.get("eligibility", {})}
    b = int(state["next_batch"]) - 1
    new_labeled = len(state["matured"]) - int(state["matured_at_attempt"])
    last = state["last_attempt_batch"]
    cooldown_ok = last is None or b - last >= int(elig["cooldown_batches"])
    unlocked = not (paths.runs / "retrain.lock").exists()
    eligible = new_labeled >= int(elig["min_new_engines"]) and cooldown_ok and unlocked
    return {"retrain": eligible, "reason": "periodic", "new_labeled": new_labeled}


# --------------------------------------------------------------------------- retraining
def build_context(cfg: dict[str, Any], data_root: Path, base: Path, **over: Any) -> PipelineContext:
    paths, scn = Paths(base), _read(Paths(base).scenario)
    sc = Scenario(cfg, data_root, base)
    release_cfg = {
        **cfg["release"],
        "subsets": sorted({scn["old_subset"], scn["new_subset"]}),
        "seed": int(scn["seed"]),
    }
    protected = set(scn["gate_cohorts"]["old"]) | set(scn["gate_cohorts"]["new"])
    protected |= set(scn["evaluation_cohorts"]["old"]) | set(scn["evaluation_cohorts"]["new"])
    return PipelineContext(
        releases_dir=paths.releases,
        runs_dir=paths.runs,
        frames=sc.rows,
        gate_engines=scn["gate_cohorts"],
        protected=protected,
        release_cfg=release_cfg,
        split_id=scn["split_id"],
        gate_cfg=GateConfig.from_dict(cfg.get("gates")),
        endpoints={"per_engine": 5, "max_rul": 200, "seed": 42, **cfg.get("endpoints", {})},
        data_files=sc.data_files(),
        **over,
    )


def training_pool(base: Path) -> list[str]:
    state = _read(Paths(base).state)
    scn = _read(Paths(base).scenario)
    return sorted(set(scn["initial_engines"]) | set(state["matured"]))


def run_id_for(base: Path) -> str:
    """The idempotent run id for 'retrain the current champion on the current pool'."""
    return retrain_run_id(current_release(Paths(base).releases) or "", training_pool(base))


def retrain_once(
    cfg: dict[str, Any], data_root: Path, base: Path, reason: str, **ctx_over: Any
) -> dict[str, Any]:
    """All steps under the lock (CLI / tests); the DAG calls `run_step` per task."""
    pipeline = RetrainingPipeline(build_context(cfg, data_root, base, **ctx_over))
    result = pipeline.run(training_pool(base), reason)
    finalize(base, result["outcome"], training_pool(base))
    return result


def run_step(
    cfg: dict[str, Any],
    data_root: Path,
    base: Path,
    step: str,
    run_id: str | None = None,
    reason: str = "manual",
    **ctx_over: Any,
) -> dict[str, Any]:
    """One DAG task. `acquire_lock`/`release_lock` bracket the run; every other step is a
    resumable pipeline step keyed by the idempotent run id handed on from `snapshot`."""
    paths = Paths(base)
    if step == "release_lock":
        release_lock(paths.runs)
        return {"run_id": run_id, "released": True}
    pipeline = RetrainingPipeline(build_context(cfg, data_root, base, **ctx_over))
    pool = training_pool(base)
    if step == "acquire_lock":
        rid = run_id_for(base)
        acquire_lock(paths.runs, rid, pipeline.ctx.lock_timeout_s)
        return {"run_id": rid}
    if step == "snapshot":
        champion = current_release(paths.releases) or ""
        rid = run_id or retrain_run_id(champion, pool)
        return {"run_id": rid, **pipeline.snapshot(rid, pool, reason, champion)}
    if run_id is None:
        raise ValueError(f"step {step!r} needs the run_id returned by 'snapshot'")
    if step == "report":
        audit = pipeline.report(run_id)
        outcome = _read(pipeline.run_dir(run_id) / "promote.json")["outcome"]
        finalize(base, outcome, pool)
        return {"run_id": run_id, "audit": str(audit), "outcome": outcome}
    fn = getattr(pipeline, step, None)
    if (
        step not in {"validate", "version_data", "train", "gate", "register", "promote"}
        or fn is None
    ):
        raise ValueError(f"unknown retraining step {step!r}")
    return {"run_id": run_id, **fn(run_id)}


def finalize(base: Path, outcome: str, pool: list[str]) -> None:
    """Record the attempt so eligibility counts only labels that arrived after it."""
    paths = Paths(base)
    state = _read(paths.state)
    state["last_attempt_batch"] = int(state["next_batch"]) - 1
    state["matured_at_attempt"] = len(state["matured"])
    state["pending"] = None
    if outcome == "promoted":
        state["champion"] = current_release(paths.releases)
        state["champion_train_engines"] = list(pool)
        state["drift_streak"] = 0
        state["perf_streak"] = 0
    write_json(paths.state, state)


__all__ = [
    "Paths",
    "Scenario",
    "build_context",
    "finalize",
    "init_scenario",
    "monitor_step",
    "periodic_check",
    "retrain_once",
    "run_id_for",
    "run_step",
    "training_pool",
]
