"""Operational retraining pipeline (the steps an Airflow DAG runs).

snapshot -> validate -> version data -> train fresh candidate -> evaluate vs champion on the
frozen old/new gate cohorts -> register -> promote only if every gate passes (health check,
canary, rollback) -> audit report.

Properties required by the specification:
- idempotent run IDs: the ID is a hash of (champion, training pool), so re-running the same
  request resumes the same run instead of creating a duplicate;
- resumable artifact writes: every step writes its JSON atomically and a `.done` marker; a
  re-run skips finished steps and a crash leaves no half-written step output;
- concurrency lock: one retraining run at a time (stale locks expire);
- failure alerts: any step failure is appended to `alerts.jsonl` and re-raised;
- training never runs inside HTTP request handlers.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from industrial_pulse.data.splits import assert_disjoint
from industrial_pulse.evaluation.endpoints import sample_endpoints
from industrial_pulse.mlops.gates import GateConfig, evaluate_gates
from industrial_pulse.mlops.lifecycle import (
    bootstrap_rmse_gain,
    cohort_metrics,
    promote_release,
    release_size_mb,
    smoke_test,
)
from industrial_pulse.mlops.simulation import validate_training_pool
from industrial_pulse.registry.bundle import ModelBundle, current_release
from industrial_pulse.registry.release import build_release_from_frames
from industrial_pulse.utils.runinfo import file_hash, json_hash, utc_now, write_json

STEPS = ("snapshot", "validate", "version_data", "train", "gate", "register", "promote", "report")


class ConcurrentRunError(RuntimeError):
    """Another retraining run holds the lock."""


@dataclass
class PipelineContext:
    releases_dir: Path
    runs_dir: Path
    frames: Callable[[list[str]], pd.DataFrame]  # engine keys -> labelled trajectories
    gate_engines: dict[str, list[str]]  # {"old": [...], "new": [...]} validation cohorts
    protected: set[str]  # gate + evaluation engines that must never be trained on
    release_cfg: dict[str, Any]
    split_id: str
    gate_cfg: GateConfig = field(default_factory=GateConfig)
    endpoints: dict[str, Any] = field(
        default_factory=lambda: {"per_engine": 5, "max_rul": 200, "seed": 42}
    )
    data_files: list[Path] = field(default_factory=list)  # processed files to hash (DVC-tracked)
    tracker: Any = None
    lock_timeout_s: float = 6 * 3600.0
    before_health_check: Callable[[Path], None] | None = None  # fault injection (tests)


def retrain_run_id(champion: str, pool: list[str]) -> str:
    """Idempotent: same champion + same pool => same run."""
    return "rt-" + json_hash({"champion": champion, "pool": sorted(pool)})[:12]


def acquire_lock(runs_dir: Path, run_id: str, timeout_s: float = 6 * 3600.0) -> None:
    """Take the single retraining lock (stale locks from crashed runs expire)."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    lock = runs_dir / "retrain.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        age = time.time() - lock.stat().st_mtime
        if age < timeout_s:
            raise ConcurrentRunError(f"retraining already running: {lock.read_text()}") from None
        lock.unlink()
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"{run_id} pid={os.getpid()} at={utc_now()}")


def release_lock(runs_dir: Path) -> None:
    (runs_dir / "retrain.lock").unlink(missing_ok=True)


@contextlib.contextmanager
def retrain_lock(runs_dir: Path, run_id: str, timeout_s: float = 6 * 3600.0) -> Iterator[None]:
    acquire_lock(runs_dir, run_id, timeout_s)
    try:
        yield
    finally:
        release_lock(runs_dir)


class RetrainingPipeline:
    def __init__(self, ctx: PipelineContext) -> None:
        self.ctx = ctx

    # ------------------------------------------------------------------ plumbing
    def run_dir(self, run_id: str) -> Path:
        d = self.ctx.runs_dir / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _step(self, run_id: str, name: str, fn: Callable[[Path], dict[str, Any]]) -> dict[str, Any]:
        """Run a step once; later calls return the stored result (resume after a crash)."""
        d = self.run_dir(run_id)
        out, done = d / f"{name}.json", d / f"{name}.done"
        if done.exists() and out.exists():
            return json.loads(out.read_text())
        try:
            result = fn(d)
        except Exception as exc:
            self.alert(run_id, name, exc)
            raise
        write_json(out, {**result, "step": name, "finished_at": utc_now()})  # atomic
        done.write_text(utc_now())
        return json.loads(out.read_text())

    def alert(self, run_id: str, step: str, exc: Exception) -> None:
        line = {
            "at": utc_now(),
            "run_id": run_id,
            "step": step,
            "error": f"{type(exc).__name__}: {exc}",
        }
        self.ctx.runs_dir.mkdir(parents=True, exist_ok=True)
        with (self.ctx.runs_dir / "alerts.jsonl").open("a") as fh:
            fh.write(json.dumps(line) + "\n")

    # ------------------------------------------------------------------ steps
    def snapshot(self, run_id: str, pool: list[str], reason: str, champion: str) -> dict[str, Any]:
        def fn(_: Path) -> dict[str, Any]:
            return {
                "run_id": run_id,
                "reason": reason,
                "champion": champion,
                "pool": sorted(pool),
                "pool_sha256": json_hash(sorted(pool)),
                "n_engines": len(pool),
            }

        return self._step(run_id, "snapshot", fn)

    def validate(self, run_id: str) -> dict[str, Any]:
        snap = json.loads((self.run_dir(run_id) / "snapshot.json").read_text())

        def fn(_: Path) -> dict[str, Any]:
            assert_disjoint(
                {
                    "pool": snap["pool"],
                    "gate": sorted(
                        set(self.ctx.gate_engines["old"]) | set(self.ctx.gate_engines["new"])
                    ),
                }
            )
            problems = validate_training_pool(self.ctx.frames(snap["pool"]), self.ctx.protected)
            if problems:
                raise ValueError("training pool failed validation: " + "; ".join(problems))
            return {"valid": True, "problems": []}

        return self._step(run_id, "validate", fn)

    def version_data(self, run_id: str) -> dict[str, Any]:
        def fn(_: Path) -> dict[str, Any]:
            files = {str(p): file_hash(p) for p in self.ctx.data_files if p.is_file()}
            return {
                "data_sha256": files,
                "dataset_version": json_hash(files)[:12],
                "dvc": "see dvc.lock",
            }

        return self._step(run_id, "version_data", fn)

    def train(self, run_id: str) -> dict[str, Any]:
        ctx = self.ctx
        snap = json.loads((self.run_dir(run_id) / "snapshot.json").read_text())

        def fn(_: Path) -> dict[str, Any]:
            release_id = run_id
            target = ctx.releases_dir / release_id
            t0, c0 = time.perf_counter(), time.process_time()
            if not target.exists():  # releases are immutable; reuse an identical earlier build
                gate_keys = sorted(set(ctx.gate_engines["old"]) | set(ctx.gate_engines["new"]))
                build_release_from_frames(
                    ctx.release_cfg,
                    {"train": ctx.frames(snap["pool"]), "validation": ctx.frames(gate_keys)},
                    ctx.releases_dir,
                    ctx.split_id,
                    release_id=release_id,
                    extra_fields={
                        "lineage": {
                            "role": "candidate",
                            "run_id": run_id,
                            "champion": snap["champion"],
                            "reason": snap["reason"],
                            "n_train_engines": snap["n_engines"],
                            "train_engines_sha256": snap["pool_sha256"],
                        }
                    },
                    activate=False,
                )
            return {
                "release_id": release_id,
                "train_wall_s": time.perf_counter() - t0,
                "train_cpu_s": time.process_time() - c0,
            }

        return self._step(run_id, "train", fn)

    def gate(self, run_id: str) -> dict[str, Any]:
        ctx = self.ctx
        train = json.loads((self.run_dir(run_id) / "train.json").read_text())
        snap = json.loads((self.run_dir(run_id) / "snapshot.json").read_text())

        def fn(_: Path) -> dict[str, Any]:
            champion = ModelBundle.load(ctx.releases_dir / snap["champion"])
            cand_dir = ctx.releases_dir / train["release_id"]
            cand = ModelBundle.load(cand_dir)
            ep = {**{"per_engine": 5, "max_rul": 200, "seed": 42}, **ctx.endpoints}
            horizon = int(ctx.release_cfg["anomaly"].get("horizon", 30))
            champ_m, cand_m, ep_c, ep_n = {}, {}, {}, {}
            for i, dom in enumerate(("old", "new")):
                frame = ctx.frames(ctx.gate_engines[dom])
                endpoints = sample_endpoints(
                    frame, per_engine=ep["per_engine"], max_rul=ep["max_rul"], seed=ep["seed"] + i
                )
                champ_m[dom], ep_c[dom] = cohort_metrics(champion, frame, endpoints, horizon)
                cand_m[dom], ep_n[dom] = cohort_metrics(cand, frame, endpoints, horizon)
            canary = ctx.frames(ctx.gate_engines["old"][:2] + ctx.gate_engines["new"][:2])
            smoke, champ_smoke = smoke_test(cand, canary), smoke_test(champion, canary)
            decision = evaluate_gates(
                champ_m,
                cand_m,
                {
                    "latency_p95_ms": smoke["latency_p95_ms"],
                    "latency_median_ms": smoke["latency_median_ms"],
                    "champion_latency_median_ms": champ_smoke["latency_median_ms"],
                    "model_mb": release_size_mb(cand_dir),
                    "train_seconds": train["train_wall_s"],
                },
                ctx.gate_cfg,
                smoke_ok=smoke["ok"],
            )
            ci = bootstrap_rmse_gain(ep_c["new"], ep_n["new"], n_boot=1000, seed=ep["seed"])
            return {**decision, "rmse_gain_ci": ci, "smoke_error": smoke["error"]}

        return self._step(run_id, "gate", fn)

    def register(self, run_id: str) -> dict[str, Any]:
        gate = json.loads((self.run_dir(run_id) / "gate.json").read_text())
        snap = json.loads((self.run_dir(run_id) / "snapshot.json").read_text())

        def fn(_: Path) -> dict[str, Any]:
            tracker = self.ctx.tracker
            if tracker is None or not tracker.enabled:
                return {"registered": False, "note": "no tracking backend configured"}
            rec = {
                "stream": "production",
                "seed": 0,
                "policy": "retrain",
                "batch": 0,
                "candidate": run_id,
                "trigger_reason": snap["reason"],
                "n_train_engines": snap["n_engines"],
                "n_new_engines": 0,
                "n_train_rows": 0,
                "outcome": "promoted" if gate["promote"] else "rejected",
                "champion": snap["champion"],
                **gate["values"],
            }
            tracker.log_candidate(rec, self.ctx.releases_dir / run_id, "candidate")
            return {"registered": True}

        return self._step(run_id, "register", fn)

    def promote(self, run_id: str) -> dict[str, Any]:
        ctx = self.ctx
        gate = json.loads((self.run_dir(run_id) / "gate.json").read_text())
        snap = json.loads((self.run_dir(run_id) / "snapshot.json").read_text())

        def fn(_: Path) -> dict[str, Any]:
            if not gate["promote"]:
                return {"outcome": "rejected", "failed_gates": gate["failed_gates"]}
            canary = ctx.frames(ctx.gate_engines["old"][:2] + ctx.gate_engines["new"][:2])
            res = promote_release(
                ctx.releases_dir,
                run_id,
                canary,
                detail={"run_id": run_id, "reason": snap["reason"], "gates": gate["values"]},
                before_health_check=ctx.before_health_check,
            )
            outcome = "promoted" if res["promoted"] else "rolled_back"
            if res["promoted"] and ctx.tracker is not None:
                ctx.tracker.mark_promoted("production", 0, "retrain", run_id)
            return {"outcome": outcome, "current": current_release(ctx.releases_dir), **res}

        return self._step(run_id, "promote", fn)

    def report(self, run_id: str) -> Path:
        d = self.run_dir(run_id)

        def fn(_: Path) -> dict[str, Any]:
            parts = {
                s: json.loads((d / f"{s}.json").read_text())
                for s in STEPS[:-1]
                if (d / f"{s}.json").exists()
            }
            lines = [
                f"# Retraining audit {run_id}",
                "",
                f"- reason: {parts['snapshot']['reason']}",
                f"- champion before: {parts['snapshot']['champion']}",
                f"- training engines: {parts['snapshot']['n_engines']}",
                f"- candidate release: {parts['train']['release_id']}",
                f"- outcome: **{parts['promote']['outcome']}**",
                f"- failed gates: {', '.join(parts['gate']['failed_gates']) or 'none'}",
                f"- current release now: {current_release(self.ctx.releases_dir)}",
                "",
                "Gate values (new-domain RMSE gain, old-domain loss, NASA/recall changes):",
                "",
                "```json",
                json.dumps(parts["gate"]["values"], indent=2, default=str),
                "```",
            ]
            (d / "audit.md").write_text("\n".join(lines))
            return {"path": str(d / "audit.md")}

        self._step(run_id, "report", fn)
        return d / "audit.md"

    # ------------------------------------------------------------------ whole run
    def run(self, pool: list[str], reason: str) -> dict[str, Any]:
        """Run all steps for one request under the concurrency lock (resumable)."""
        champion = current_release(self.ctx.releases_dir)
        if champion is None:
            raise RuntimeError("no current release to retrain against")
        run_id = retrain_run_id(champion, pool)
        with retrain_lock(self.ctx.runs_dir, run_id, self.ctx.lock_timeout_s):
            self.snapshot(run_id, pool, reason, champion)
            self.validate(run_id)
            self.version_data(run_id)
            self.train(run_id)
            gate = self.gate(run_id)
            self.register(run_id)
            promo = self.promote(run_id)
            self.report(run_id)
        return {"run_id": run_id, "outcome": promo["outcome"], "failed_gates": gate["failed_gates"]}

    def purge(self, run_id: str) -> None:  # operator tool: forget a run to force a re-run
        shutil.rmtree(self.ctx.runs_dir / run_id, ignore_errors=True)
