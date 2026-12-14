"""Airflow DAG `ip_retraining`: the one pipeline behind both the periodic and drift strategies.

snapshot eligible data -> validate schema/partitions -> version data -> train a fresh candidate
-> evaluate on the frozen old/new gate cohorts and compare with the champion -> register ->
promote only if every gate passes (health check, canary replay, rollback) -> audit report.

Safety properties: one concurrent run (max_active_runs=1 plus a file lock released even on
failure), idempotent run id (hash of champion + training pool), resumable steps (a retry skips
steps that already wrote their output), retries and timeouts from DEFAULT_ARGS, failure alerts.
Training never runs inside an HTTP request handler.

Every step runs in the application's own environment (`IP_PYTHON`), never in Airflow's
interpreter. Those tasks see only their arguments, so each one is handed its step name and the
run id from the step before.
"""

from __future__ import annotations

from datetime import datetime

from industrial_pulse.mlops.airflow_support import (
    DEFAULT_ARGS,
    IP_PYTHON,
    dag,
    notify_failure,
    task,
)

STEPS = ["validate", "version_data", "train", "gate", "register", "promote"]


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
    @task.external_python(
        python=IP_PYTHON, expect_airflow=False, on_failure_callback=notify_failure
    )
    def acquire_lock() -> str:
        # Runs in IP_PYTHON: self-contained, imports happen here.
        from industrial_pulse.mlops.dag_steps import step

        return step("acquire_lock")["run_id"]

    @task.external_python(
        python=IP_PYTHON, expect_airflow=False, on_failure_callback=notify_failure
    )
    def snapshot(run_id: str, reason: str) -> str:
        from industrial_pulse.mlops.dag_steps import step

        return step("snapshot", run_id, reason or "manual")["run_id"]

    def make(name: str):
        @task.external_python(
            task_id=name,
            python=IP_PYTHON,
            expect_airflow=False,
            on_failure_callback=notify_failure,
        )
        def run(run_id: str, step_name: str) -> str:
            from industrial_pulse.mlops.dag_steps import step

            return step(step_name, run_id)["run_id"]

        return run

    @task.external_python(
        python=IP_PYTHON, expect_airflow=False, on_failure_callback=notify_failure
    )
    def report(run_id: str) -> dict:
        from industrial_pulse.mlops.dag_steps import step

        return step("report", run_id)

    @task.external_python(python=IP_PYTHON, expect_airflow=False, trigger_rule="all_done")
    def release_lock(run_id: str | None = None) -> None:
        from industrial_pulse.mlops.dag_steps import step

        step("release_lock", run_id)

    rid = acquire_lock()
    current = snapshot(rid, "{{ params.reason }}")
    for name in STEPS:
        current = make(name)(current, name)
    done = report(current)
    done >> release_lock(rid)


ip_retraining()
