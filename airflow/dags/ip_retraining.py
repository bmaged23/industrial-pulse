"""Airflow DAG `ip_retraining`: the one pipeline behind both the periodic and drift strategies.

snapshot eligible data -> validate schema/partitions -> version data -> train a fresh candidate
-> evaluate on the frozen old/new gate cohorts and compare with the champion -> register ->
promote only if every gate passes (health check, canary replay, rollback) -> audit report.

Safety properties: one concurrent run (max_active_runs=1 plus a file lock released even on
failure), idempotent run id (hash of champion + training pool), resumable steps (a retry skips
steps that already wrote their output), retries and timeouts from DEFAULT_ARGS, failure alerts.
Training never runs inside an HTTP request handler.
"""

from __future__ import annotations

from datetime import datetime

from industrial_pulse.mlops.airflow_support import (
    BASE_DIR,
    DATA_DIR,
    DEFAULT_ARGS,
    dag,
    load_cfg,
    notify_failure,
    task,
)

STEPS = ["validate", "version_data", "train", "gate", "register", "promote"]


def _step(step: str, run_id: str | None = None, reason: str = "manual") -> dict:
    from industrial_pulse.mlops.service import run_step

    return run_step(load_cfg(), DATA_DIR, BASE_DIR, step, run_id, reason)


@dag(
    dag_id="ip_retraining",
    schedule=None,  # triggered by ip_monitor (drift) or ip_periodic (schedule)
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={"reason": "manual"},
    on_failure_callback=notify_failure,
    tags=["industrial-pulse", "retraining"],
)
def ip_retraining():
    @task(on_failure_callback=notify_failure)
    def acquire_lock() -> str:
        return _step("acquire_lock")["run_id"]

    @task(on_failure_callback=notify_failure)
    def snapshot(run_id: str, **context) -> str:
        reason = context["params"].get("reason", "manual")
        return _step("snapshot", run_id, reason)["run_id"]

    def make(step: str):
        @task(task_id=step, on_failure_callback=notify_failure)
        def run(run_id: str) -> str:
            return _step(step, run_id)["run_id"]

        return run

    @task(on_failure_callback=notify_failure)
    def report(run_id: str) -> dict:
        return _step("report", run_id)

    @task(trigger_rule="all_done")
    def release_lock(run_id: str | None = None) -> None:
        _step("release_lock", run_id)

    rid = acquire_lock()
    current = snapshot(rid)
    for name in STEPS:
        current = make(name)(current)
    done = report(current)
    done >> release_lock(rid)


ip_retraining()
