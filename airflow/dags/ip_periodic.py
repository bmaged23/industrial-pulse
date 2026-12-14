"""Airflow DAG `ip_periodic`: periodic strategy (B). A schedule fires, the same eligibility rules
apply, then the same retraining DAG runs. No special training code path exists for B.

The eligibility check runs in the application's own environment (`IP_PYTHON`); only the yes/no
decision and the trigger run in Airflow's interpreter."""

from __future__ import annotations

import os
from datetime import datetime

from industrial_pulse.mlops.airflow_support import (
    DEFAULT_ARGS,
    IP_PYTHON,
    TriggerDagRunOperator,
    dag,
    task,
)

SCHEDULE = os.environ.get("IP_PERIODIC_SCHEDULE", "@weekly") or None


@dag(
    dag_id="ip_periodic",
    schedule=SCHEDULE,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["industrial-pulse", "retraining", "periodic"],
)
def ip_periodic():
    # One XCom for the whole result: from `-> dict` Airflow would infer multiple_outputs and store
    # each key on its own, and Airflow 3.0 cannot store a key whose value is None.
    @task.external_python(python=IP_PYTHON, expect_airflow=False, multiple_outputs=False)
    def check() -> dict:
        # Runs in IP_PYTHON: self-contained, imports happen here.
        from industrial_pulse.mlops.dag_steps import periodic

        return periodic()

    @task.short_circuit
    def eligible(decision: dict) -> bool:
        return bool(decision.get("retrain"))

    trigger = TriggerDagRunOperator(
        task_id="trigger_retraining",
        trigger_dag_id="ip_retraining",
        conf={"reason": "periodic"},
        wait_for_completion=False,
    )
    eligible(check()) >> trigger


ip_periodic()
