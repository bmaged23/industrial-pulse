"""Controlled retraining simulation (Task 5).

One ordered arrival stream is replayed, identically, to policies A (static), B (periodic) and
C (drift/performance-triggered). Each batch is handled in this order:

1. the deployed release predicts the batch's sampled endpoints *before* anything is learned
   from it (prequential evaluation);
2. unlabelled raw rows are checked against the deployed release's training reference (drift);
3. labels of the batch that arrived `label_delay` batches earlier mature (complete engines);
   the matured error of the predictions made at that time feeds the performance monitor;
4. the policy decides whether a retrain is due; a retrain also needs eligibility (enough newly
   labelled engines, cooldown, no concurrent run, valid data);
5. a fresh candidate is trained from scratch on ALL matured labelled engines (old + new),
   compared with the champion on the validation (gate) cohorts and promoted only if every
   gate passes; promotion is health-checked and rolled back on any error.

Decisions only read matured labels. Gate cohorts and evaluation cohorts are disjoint from all
training engines and the official test set is never touched.
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from industrial_pulse.data.cmapss import SENSOR_COLS, SETTING_COLS
from industrial_pulse.data.splits import assert_disjoint
from industrial_pulse.evaluation.endpoints import sample_endpoints
from industrial_pulse.evaluation.metrics import regression_report
from industrial_pulse.mlops.gates import GateConfig, evaluate_gates
from industrial_pulse.mlops.lifecycle import (
    bootstrap_rmse_gain,
    cohort_metrics,
    promote_release,
    release_size_mb,
    smoke_test,
)
from industrial_pulse.monitoring.drift import DriftConfig, DriftMonitor
from industrial_pulse.registry.bundle import ModelBundle, set_current
from industrial_pulse.registry.release import build_release_from_frames

log = logging.getLogger(__name__)

POLICIES = {"A": "static", "B": "periodic", "C": "drift"}


# --------------------------------------------------------------------------- streams
@dataclass
class StreamSpec:
    name: str
    seed: int
    old_subset: str
    new_subset: str
    initial: list[str]
    batches: list[list[str]]
    batch_domain: list[str]  # "old", "new" (shifted) or "same" (no-drift control)
    onset: int | None  # first shifted batch; None = no drift anywhere
    gate: dict[str, list[str]]
    evaluation: dict[str, list[str]]
    label_delay: int

    def arrival_engines(self) -> list[str]:
        return [e for b in self.batches for e in b]


def _engines(split: dict, part: str, subset: str) -> list[str]:
    return sorted(k for k in split["engines"][part] if k.startswith(f"{subset}/"))


def build_stream(kind: str, split: dict, cfg: dict[str, Any], seed: int) -> StreamSpec:
    """Reproducible arrival manifest from the locked engine-level split.

    shifted: the initial champion is trained on `n_initial` old-domain engines; the next
        `prefix_batches` batches are still old-domain (no drift); then `shifted_batches` batches
        arrive from the new domain (operating-condition shift).
    control: old = new = one domain; the same batch structure with no shift anywhere.
    Gate (validation) and evaluation cohorts come from the split's validation/holdout engines,
    so they are disjoint from every engine that can ever be trained on.
    """
    size = int(cfg["batch_size"])
    n_initial = int(cfg["n_initial"])
    prefix, shifted = int(cfg["prefix_batches"]), int(cfg["shifted_batches"])
    delay = int(cfg["label_delay_batches"])
    rng = np.random.default_rng(seed)
    if kind == "shifted":
        old_s, new_s = cfg["old_subset"], cfg["new_subset"]
        old_pool = rng.permutation(_engines(split, "train", old_s)).tolist()
        new_pool = rng.permutation(_engines(split, "train", new_s)).tolist()
        if len(old_pool) < n_initial + prefix * size:
            raise ValueError(f"{old_s}: not enough train engines for initial + prefix batches")
        initial = old_pool[:n_initial]
        pre = old_pool[n_initial : n_initial + prefix * size]
        n_new = min(shifted, len(new_pool) // size)
        post = new_pool[: n_new * size]
        batches = [pre[i : i + size] for i in range(0, len(pre), size)]
        batches += [post[i : i + size] for i in range(0, len(post), size)]
        domains = ["old"] * prefix + ["new"] * n_new
        onset: int | None = prefix
    elif kind == "control":
        old_s = new_s = cfg["new_subset"]
        pool = rng.permutation(_engines(split, "train", new_s)).tolist()
        n_batches = min(prefix + shifted, (len(pool) - n_initial) // size)
        initial = pool[:n_initial]
        arr = pool[n_initial : n_initial + n_batches * size]
        batches = [arr[i : i + size] for i in range(0, len(arr), size)]
        domains = ["same"] * n_batches
        onset = None
    else:
        raise ValueError(f"Unknown stream kind {kind!r}")
    stream = StreamSpec(
        name=kind,
        seed=seed,
        old_subset=old_s,
        new_subset=new_s,
        initial=initial,
        batches=batches,
        batch_domain=domains,
        onset=onset,
        gate={
            "old": _engines(split, "validation", old_s),
            "new": _engines(split, "validation", new_s),
        },
        evaluation={
            "old": _engines(split, "holdout", old_s),
            "new": _engines(split, "holdout", new_s),
        },
        label_delay=delay,
    )
    assert_disjoint(
        {
            "initial": stream.initial,
            "arrivals": stream.arrival_engines(),
            "gate": sorted(set(stream.gate["old"]) | set(stream.gate["new"])),
            "evaluation": sorted(set(stream.evaluation["old"]) | set(stream.evaluation["new"])),
        }
    )
    return stream


def stream_manifest(stream: StreamSpec) -> dict[str, Any]:
    return {
        "name": stream.name,
        "seed": stream.seed,
        "old_subset": stream.old_subset,
        "new_subset": stream.new_subset,
        "onset_batch": stream.onset,
        "label_delay_batches": stream.label_delay,
        "initial_engines": stream.initial,
        "batches": [
            {"batch": i, "domain": d, "engines": b}
            for i, (b, d) in enumerate(zip(stream.batches, stream.batch_domain, strict=True))
        ],
        "gate_cohorts": stream.gate,
        "evaluation_cohorts": stream.evaluation,
    }


# --------------------------------------------------------------------------- pure helpers
def trigger_sequence(
    psi_tables: list[pd.Series | None], psi_threshold: float, feature_share: float, consecutive: int
) -> list[bool]:
    """Per-batch drift trigger from stored per-feature PSI (None = ineligible batch)."""
    streak, out = 0, []
    for psi in psi_tables:
        if psi is None:
            out.append(False)
            continue
        share = float((psi > psi_threshold).mean())
        streak = streak + 1 if share >= feature_share else 0
        out.append(streak >= consecutive)
    return out


def performance_trigger_sequence(ratios: list[float | None], limit: float, consecutive: int):
    """Per-batch performance trigger from matured RMSE / reference RMSE (None = not matured)."""
    streak, out = 0, []
    for r in ratios:
        if r is None or not np.isfinite(r):
            out.append(False)
            continue
        streak = streak + 1 if r > limit else 0
        out.append(streak >= consecutive)
    return out


def validate_training_pool(frame: pd.DataFrame, forbidden: set[str]) -> list[str]:
    """Data validation before a retrain; returns the list of problems (empty = valid)."""
    problems: list[str] = []
    need = {"engine_key", "cycle", "rul", *SENSOR_COLS, *SETTING_COLS}
    missing = need - set(frame.columns)
    if missing:
        return [f"missing columns: {sorted(missing)[:5]}"]
    if frame.empty:
        return ["empty training pool"]
    if "partition" in frame and (frame["partition"] == "test").any():
        problems.append("official test rows in the training pool")
    leaked = forbidden & set(frame["engine_key"].unique())
    if leaked:
        problems.append(f"gate/evaluation engines in the training pool: {sorted(leaked)[:3]}")
    values = frame[[*SENSOR_COLS, *SETTING_COLS, "rul"]].to_numpy(float)
    if not np.isfinite(values).all():
        problems.append("non-finite values")
    if (frame["rul"] < 0).any():
        problems.append("negative RUL labels")
    return problems


# --------------------------------------------------------------------------- simulator
def _timed(fn: Callable[[], Any]) -> tuple[Any, float, float]:
    w0, c0 = time.perf_counter(), time.process_time()
    out = fn()
    return out, time.perf_counter() - w0, time.process_time() - c0


class Simulator:
    """Replays one stream to the three policies with a shared initial champion."""

    def __init__(
        self,
        frames: pd.DataFrame,
        stream: StreamSpec,
        split_id: str,
        cfg: dict[str, Any],
        workdir: Path,
        tracker: Any = None,
        fault_hook: Callable[[str, int], Callable[[Path], None] | None] | None = None,
    ) -> None:
        self.stream, self.split_id, self.cfg = stream, split_id, cfg
        self.workdir = Path(workdir)
        self.tracker = tracker
        self.fault_hook = fault_hook  # (policy, batch) -> before_health_check hook or None
        self.gate_cfg = GateConfig.from_dict(cfg.get("gates"))
        self.drift_cfg = DriftConfig.from_dict(cfg.get("drift"))
        self.perf = {"ratio_limit": 1.5, "consecutive": 2, **cfg.get("performance", {})}
        self.elig = {"min_new_engines": 10, "cooldown_batches": 2, **cfg.get("eligibility", {})}
        self.period = int(cfg.get("periodic_every", 5))
        ep = {"per_engine": 5, "max_rul": 200, "seed": 42, **cfg.get("endpoints", {})}
        self.release_cfg = {
            **cfg["release"],
            "subsets": sorted({stream.old_subset, stream.new_subset}),
            "seed": stream.seed,
        }
        self.by_engine = {k: g for k, g in frames.groupby("engine_key", sort=True)}
        self.forbidden = set(stream.gate["old"]) | set(stream.gate["new"])
        self.forbidden |= set(stream.evaluation["old"]) | set(stream.evaluation["new"])

        def sample(keys: list[str], offset: int) -> pd.DataFrame:
            return sample_endpoints(
                self.rows(keys),
                per_engine=ep["per_engine"],
                max_rul=ep["max_rul"],
                seed=ep["seed"] + offset,
            )

        arrivals = stream.arrival_engines()
        self.ep_arrival = sample(arrivals, 0)
        self.ep = {
            ("gate", "old"): sample(stream.gate["old"], 1),
            ("gate", "new"): sample(stream.gate["new"], 2),
            ("eval", "old"): sample(stream.evaluation["old"], 3),
            ("eval", "new"): sample(stream.evaluation["new"], 4),
        }
        same = stream.old_subset == stream.new_subset
        if same:  # control: one domain, so the "old" and "new" cohorts coincide
            self.ep[("gate", "new")] = self.ep[("gate", "old")]
            self.ep[("eval", "new")] = self.ep[("eval", "old")]
        canary_keys = stream.gate["old"][:2] + [k for k in stream.gate["new"][:2] if not same]
        self.canary = self.rows(canary_keys)
        self._metrics_cache: dict[tuple[str, str, str], tuple[dict, pd.DataFrame]] = {}
        self.initial_dir: Path | None = None
        self.initial_id = f"{stream.name}-s{stream.seed}-initial"

    # ------------------------------------------------------------------ data access
    def rows(self, keys: list[str]) -> pd.DataFrame:
        return pd.concat([self.by_engine[k] for k in sorted(keys)], ignore_index=True)

    def _release_fields(self, keys: list[str], role: str, policy: str, batch: int | None):
        return {
            "lineage": {
                "role": role,
                "stream": self.stream.name,
                "stream_seed": self.stream.seed,
                "policy": policy,
                "batch": batch,
                "n_train_engines": len(keys),
                "train_engines_sha256": _hash_keys(keys),
            }
        }

    def prepare(self) -> Path:
        """Train the initial champion once; every policy starts from an identical copy."""
        keys = self.stream.initial
        validation = self.rows(self.stream.gate["old"])  # new-domain labels do not exist yet
        out = self.workdir / "initial"
        if (out / self.initial_id).exists():
            shutil.rmtree(out / self.initial_id)
        self.initial_dir = build_release_from_frames(
            self.release_cfg,
            {"train": self.rows(keys), "validation": validation},
            out,
            self.split_id,
            release_id=self.initial_id,
            extra_fields=self._release_fields(keys, "initial_champion", "-", None),
            activate=False,
        )
        return self.initial_dir

    # ------------------------------------------------------------------ evaluation caches
    def metrics_on(self, bundle: ModelBundle, kind: str, domain: str):
        """Cohort metrics of a release on a gate/eval cohort (cached per release)."""
        key = (bundle.release_id, kind, domain)
        if key not in self._metrics_cache:
            keys = (self.stream.gate if kind == "gate" else self.stream.evaluation)[domain]
            self._metrics_cache[key] = cohort_metrics(
                bundle,
                self.rows(keys),
                self.ep[(kind, domain)],
                horizon=int(self.release_cfg["anomaly"].get("horizon", 30)),
            )
        return self._metrics_cache[key]

    def _monitor(self, train_keys: list[str]) -> DriftMonitor:
        return DriftMonitor(self.drift_cfg).fit(self.rows(train_keys))

    # ------------------------------------------------------------------ one policy run
    def run(self, policy: str) -> dict[str, Any]:
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy!r}; use one of {sorted(POLICIES)}")
        if self.initial_dir is None:
            self.prepare()
        st = self.stream
        wd = self.workdir / f"policy_{policy}"
        releases = wd / "releases"
        shutil.rmtree(wd, ignore_errors=True)
        releases.mkdir(parents=True)
        shutil.copytree(self.initial_dir, releases / self.initial_id)
        set_current(releases, self.initial_id, "load", {"policy": policy, "role": "initial"})
        deployed = ModelBundle.load(releases / self.initial_id)
        train_keys: dict[str, list[str]] = {self.initial_id: list(st.initial)}
        monitor = self._monitor(train_keys[self.initial_id])
        s: dict[str, Any] = {
            "perf_streak": 0,
            "last_attempt": None,
            "matured_at_attempt": 0,
            "pending": None,
            "cpu": 0.0,
            "wall": 0.0,
            "rows": 0,
        }
        matured: list[str] = []
        preq: dict[int, pd.DataFrame] = {}
        timeline: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        lock = wd / "retrain.lock"

        t_loop = time.perf_counter()
        for b, batch in enumerate(st.batches):
            if b % 3 == 0 or b == len(st.batches) - 1:
                spent = time.perf_counter() - t_loop
                eta = spent / b * (len(st.batches) - b) if b else float("nan")
                log.info(
                    "%s %s s%s: batch %d/%d, elapsed %.0fs, eta %.0fs, retrains so far %d",
                    st.name,
                    policy,
                    st.seed,
                    b + 1,
                    len(st.batches),
                    spent,
                    eta,
                    len(candidates),
                )
            released_before = deployed.release_id
            # 1. prequential prediction with the deployed release (labels not used for decisions)
            bframe = self.rows(batch)
            pred = deployed.predict_frame(bframe)[["engine_key", "cycle", "rul_pred"]]
            ep = self.ep_arrival[self.ep_arrival["engine_key"].isin(batch)]
            joined = ep.merge(bframe[["engine_key", "cycle", "rul"]], on=["engine_key", "cycle"])
            joined = joined.merge(pred, on=["engine_key", "cycle"], validate="one_to_one")
            ref_rmse = float(deployed.manifest["rul"]["validation"]["rmse"])
            preq[b] = joined.assign(ref_rmse=ref_rmse, release_id=released_before)
            batch_report = regression_report(joined["rul"], joined["rul_pred"])
            # 2. drift on unlabelled raw inputs
            drift = monitor.evaluate(bframe)
            # 3. maturing labels + matured-error performance monitor
            m = b - st.label_delay
            perf_ratio = None
            if m >= 0:
                matured += st.batches[m]
                done = preq[m]
                perf_ratio = float(
                    regression_report(done["rul"], done["rul_pred"])["rmse"]
                    / done["ref_rmse"].iloc[0]
                )
                s["perf_streak"] = (
                    s["perf_streak"] + 1 if perf_ratio > self.perf["ratio_limit"] else 0
                )
            perf_trigger = s["perf_streak"] >= int(self.perf["consecutive"])
            # 4. policy decision + eligibility
            due, reason = self._due(policy, b, drift["triggered"], perf_trigger, s["pending"])
            new_labeled = len(matured) - s["matured_at_attempt"]
            pool = list(st.initial) + matured
            problems = validate_training_pool(self.rows(pool), self.forbidden) if due else []
            cool = s["last_attempt"] is None or b - s["last_attempt"] >= int(
                self.elig["cooldown_batches"]
            )
            eligible = (
                new_labeled >= int(self.elig["min_new_engines"])
                and cool
                and not lock.exists()
                and not problems
            )
            action, outcome, cand_id = "none", "", ""
            if due and not eligible:
                s["pending"], action = reason, "wait"
            elif due:
                action, s["pending"] = "train", None
                cand_id = f"{policy}-b{b:02d}"
                rec = self._attempt(
                    policy, b, cand_id, reason, pool, releases, deployed, lock, s, drift
                )
                candidates.append(rec)
                s["last_attempt"], s["matured_at_attempt"] = b, len(matured)
                outcome = rec["outcome"]
                if rec["outcome"] == "promoted":
                    deployed = ModelBundle.load(releases / cand_id)
                    train_keys[cand_id] = pool
                    monitor = self._monitor(pool)  # new baseline version => new reference
                    s["perf_streak"] = 0
            ev_old, _ = self.metrics_on(deployed, "eval", "old")
            ev_new, _ = self.metrics_on(deployed, "eval", "new")
            timeline.append(
                {
                    "stream": st.name,
                    "seed": st.seed,
                    "policy": policy,
                    "batch": b,
                    "domain": st.batch_domain[b],
                    "n_engines": len(batch),
                    "n_endpoints": len(joined),
                    "data_problems": "; ".join(problems),
                    "release_before": released_before,
                    "preq_rmse": batch_report["rmse"],
                    "preq_mae": batch_report["mae"],
                    "preq_nasa_per_engine": batch_report["nasa_score_per_engine"],
                    "drift_eligible": drift["eligible"],
                    "drift_share": drift["drift_share"],
                    "drift_max_psi": drift.get("max_psi"),
                    "drift_streak": drift["streak"],
                    "drift_triggered": drift["triggered"],
                    "outside_envelope": drift.get("outside_operating_envelope"),
                    "drifted_features": ",".join(drift.get("drifted_features", [])[:6]),
                    "matured_engines": len(matured),
                    "new_labeled_since_attempt": new_labeled,
                    "perf_ratio": perf_ratio,
                    "perf_triggered": perf_trigger,
                    "due": due,
                    "due_reason": reason,
                    "eligible": eligible,
                    "action": action,
                    "outcome": outcome,
                    "candidate": cand_id,
                    "release_after": deployed.release_id,
                    "eval_old_rmse": ev_old["rmse"],
                    "eval_new_rmse": ev_new["rmse"],
                    "cum_train_cpu_s": s["cpu"],
                }
            )
        final = {d: self.metrics_on(deployed, "eval", d) for d in ("old", "new")}
        return {
            "timeline": timeline,
            "candidates": candidates,
            "final_metrics": {d: final[d][0] for d in final},
            "final_endpoints": {d: final[d][1] for d in final},
            "final_release": deployed.release_id,
            "releases_dir": releases,
            "train_cpu_s": s["cpu"],
            "train_wall_s": s["wall"],
            "train_rows": s["rows"],
        }

    def diagnose(self) -> dict[str, Any]:
        """Development stage: monitoring statistics of the initial champion on the stream.

        No policy runs and nothing is retrained; the per-batch PSI vectors and matured-error
        ratios are used to freeze drift/performance thresholds before policy evaluation.
        """
        if self.initial_dir is None:
            self.prepare()
        st = self.stream
        bundle = ModelBundle.load(self.initial_dir)
        monitor = self._monitor(st.initial)
        ref = float(bundle.manifest["rul"]["validation"]["rmse"])
        psi_tables: list[pd.Series | None] = []
        ratios: list[float] = []
        for batch in st.batches:
            bframe = self.rows(batch)
            ev = monitor.evaluate(bframe)
            psi_tables.append(ev["table"].set_index("feature")["psi"] if ev["eligible"] else None)
            pred = bundle.predict_frame(bframe)[["engine_key", "cycle", "rul_pred"]]
            ep = self.ep_arrival[self.ep_arrival["engine_key"].isin(batch)]
            j = ep.merge(bframe[["engine_key", "cycle", "rul"]], on=["engine_key", "cycle"])
            j = j.merge(pred, on=["engine_key", "cycle"])
            ratios.append(float(regression_report(j["rul"], j["rul_pred"])["rmse"] / ref))
        return {
            "psi": psi_tables,
            "arrival_ratio": ratios,
            "onset": st.onset,
            "label_delay": st.label_delay,
            "reference_rmse": ref,
            "domains": st.batch_domain,
        }

    # ------------------------------------------------------------------ policy rules
    def _due(
        self, policy: str, b: int, drift_trigger: bool, perf_trigger: bool, pending: str | None
    ) -> tuple[bool, str]:
        if policy == "A":
            return False, ""
        if policy == "B":
            if pending or (b + 1) % self.period == 0:
                return True, "periodic"
            return False, ""
        if pending:
            return True, pending
        if drift_trigger:
            return True, "drift"
        if perf_trigger:
            return True, "performance"
        return False, ""

    # ------------------------------------------------------------------ candidate lifecycle
    def _attempt(
        self,
        policy: str,
        b: int,
        cand_id: str,
        reason: str,
        pool: list[str],
        releases: Path,
        champion: ModelBundle,
        lock: Path,
        s: dict[str, Any],
        drift: dict[str, Any],
    ) -> dict[str, Any]:
        st = self.stream
        gate_keys = sorted(set(st.gate["old"]) | set(st.gate["new"]))
        lock.write_text(cand_id)
        try:
            cand_dir, wall, cpu = _timed(
                lambda: build_release_from_frames(
                    self.release_cfg,
                    {"train": self.rows(pool), "validation": self.rows(gate_keys)},
                    releases,
                    self.split_id,
                    release_id=cand_id,
                    extra_fields=self._release_fields(pool, "candidate", policy, b),
                    activate=False,
                )
            )
            cand = ModelBundle.load(cand_dir)
            (decision, ci, smoke), g_wall, g_cpu = _timed(
                lambda: self._gate(champion, cand, wall, cand_dir)
            )
        finally:
            lock.unlink(missing_ok=True)
        s["cpu"] += cpu + g_cpu
        s["wall"] += wall + g_wall
        s["rows"] += int(sum(len(self.by_engine[k]) for k in pool))
        outcome, promo = "rejected", {}
        if decision["promote"]:
            hook = self.fault_hook(policy, b) if self.fault_hook else None
            promo = promote_release(
                releases,
                cand_id,
                self.canary,
                detail={
                    "policy": policy,
                    "batch": b,
                    "reason": reason,
                    "gates": decision["values"],
                },
                before_health_check=hook,
            )
            outcome = "promoted" if promo["promoted"] else "rolled_back"
        rec = {
            "stream": st.name,
            "seed": st.seed,
            "policy": policy,
            "batch": b,
            "candidate": cand_id,
            "trigger_reason": reason,
            "drift_streak": drift["streak"],
            "n_train_engines": len(pool),
            "n_new_engines": len(pool) - len(st.initial),
            "n_train_rows": int(sum(len(self.by_engine[k]) for k in pool)),
            "train_wall_s": wall,
            "train_cpu_s": cpu,
            "gate_wall_s": g_wall,
            "gate_cpu_s": g_cpu,
            "outcome": outcome,
            "failed_gates": ",".join(decision["failed_gates"]),
            "smoke_error": smoke["error"],
            "health_error": promo.get("error"),
            "gain_ci_low": ci["ci_low"],
            "gain_ci_high": ci["ci_high"],
            **decision["values"],
            **{f"gate_{k}": v for k, v in decision["gates"].items()},
            "champion": champion.release_id,
        }
        if self.tracker is not None:
            self.tracker.log_candidate(rec, cand_dir, outcome)
        log.info(
            "%s %s s%s batch %d: candidate %s -> %s (%s)",
            st.name,
            policy,
            st.seed,
            b,
            cand_id,
            outcome,
            rec["failed_gates"] or "all gates",
        )
        return rec

    def _gate(self, champion: ModelBundle, cand: ModelBundle, wall: float, cand_dir: Path):
        st = self.stream
        domains = ("old",) if st.old_subset == st.new_subset else ("old", "new")
        champ_m, cand_m, ep_champ, ep_cand = {}, {}, {}, {}
        for d in domains:
            champ_m[d], ep_champ[d] = self.metrics_on(champion, "gate", d)
            cand_m[d], ep_cand[d] = self.metrics_on(cand, "gate", d)
        if len(domains) == 1:  # control: both domain labels refer to the same cohort
            champ_m["new"], cand_m["new"] = champ_m["old"], cand_m["old"]
            ep_champ["new"], ep_cand["new"] = ep_champ["old"], ep_cand["old"]
        smoke = smoke_test(cand, self.canary)
        champ_smoke = smoke_test(champion, self.canary)  # same moment => comparable latency
        decision = evaluate_gates(
            champ_m,
            cand_m,
            {
                "latency_p95_ms": smoke["latency_p95_ms"],
                "latency_median_ms": smoke["latency_median_ms"],
                "champion_latency_median_ms": champ_smoke["latency_median_ms"],
                "model_mb": release_size_mb(cand_dir),
                "train_seconds": wall,
            },
            self.gate_cfg,
            smoke_ok=smoke["ok"],
        )
        ci = bootstrap_rmse_gain(ep_champ["new"], ep_cand["new"], n_boot=1000, seed=st.seed)
        return decision, ci, smoke


def _hash_keys(keys: list[str]) -> str:
    from industrial_pulse.utils.runinfo import json_hash

    return json_hash(sorted(keys))


# --------------------------------------------------------------------------- summaries
def summarize_run(result: dict[str, Any], stream: StreamSpec, policy: str) -> dict[str, Any]:
    """One row per (stream, seed, policy) with the quantities the specification asks for."""
    tl = pd.DataFrame(result["timeline"])
    cand = pd.DataFrame(result["candidates"])
    onset = stream.onset
    trig = tl["drift_triggered"].to_numpy(bool)
    edges = [i for i in range(len(trig)) if trig[i] and (i == 0 or not trig[i - 1])]
    first_after = next(
        (i for i in range(len(trig)) if trig[i] and (onset is None or i >= onset)), None
    )
    pre = trig[: onset if onset is not None else len(trig)]
    perf = tl["perf_triggered"].to_numpy(bool)
    perf_pre = perf[: onset if onset is not None else len(perf)]
    out: dict[str, Any] = {
        "stream": stream.name,
        "seed": stream.seed,
        "policy": policy,
        "name": POLICIES[policy],
        "n_batches": len(tl),
        "n_candidates": len(cand),
        "n_promotions": int((cand["outcome"] == "promoted").sum()) if len(cand) else 0,
        "n_rejections": int((cand["outcome"] == "rejected").sum()) if len(cand) else 0,
        "n_rollbacks": int((cand["outcome"] == "rolled_back").sum()) if len(cand) else 0,
        "train_cpu_s": result["train_cpu_s"],
        "train_wall_s": result["train_wall_s"],
        "train_rows": result["train_rows"],
        "waiting_batches": int((tl["action"] == "wait").sum()),
        "drift_trigger_batches": int(trig.sum()),
        "drift_trigger_onsets": len(edges),
        "false_drift_trigger_batches": int(pre.sum()),
        "performance_trigger_batches": int(perf.sum()),
        "false_performance_trigger_batches": int(perf_pre.sum()),
        "first_drift_trigger_batch": first_after,
        "drift_detection_delay_batches": (
            None if first_after is None or onset is None else first_after - onset
        ),
        "final_release": result["final_release"],
    }
    for label, mask in (("all", np.ones(len(tl), bool)), ("post_onset", _post(tl, onset))):
        if mask.sum() == 0:
            continue
        w = tl.loc[mask]
        weights = w["n_endpoints"].to_numpy(float)
        out[f"preq_rmse_{label}"] = float(
            np.sqrt(np.average(w["preq_rmse"].to_numpy() ** 2, weights=weights))
        )
        out[f"preq_mae_{label}"] = float(np.average(w["preq_mae"], weights=weights))
    for dom in ("old", "new"):
        for k, v in result["final_metrics"][dom].items():
            out[f"final_{dom}_{k}"] = v
    return out


def _post(tl: pd.DataFrame, onset: int | None) -> np.ndarray:
    if onset is None:
        return np.zeros(len(tl), bool)
    return (tl["batch"] >= onset).to_numpy()
