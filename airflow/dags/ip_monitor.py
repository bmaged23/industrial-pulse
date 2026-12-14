"""Airflow DAG `ip_monitor`: one arrival batch per run (drift, matured performance, eligibility).

Drift triggers an investigation, never a promotion: a retraining run is requested only when
enough newly labelled complete engines exist, the cooldown elapsed and no run holds the lock;
otherwise the trigger stays pending and monitoring continues. The retraining itself is a
separate DAG (`ip_retraining`).

The check runs in the application's own environment (`IP_PYTHON`); only the yes/no decision and
the trigger run in Airflow's interpreter.
"""

from __future__ import annotations

import os
from datetime import datetime

from industrial_pulse.mlops.airflow_support import (
    DEFAULT_ARGS,
    IP_PYTHON,
    TriggerDagRunOperator,
    dag,
    notify_failure,
    task,
)

SCHEDULE = os.environ.get("IP_MONITOR_SCHEDULE") or None  # e.g. "*/10 * * * *" for the demo


@dag(
    dag_id="ip_monitor",
    schedule=SCHEDULE,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    on_failure_callback=notify_failure,
    tags=["industrial-pulse", "monitoring"],
)
def ip_monitor():
    # One XCom for the whole result: from `-> dict` Airflow would infer multiple_outputs and store
    # each key on its own, and Airflow 3.0 cannot store a key whose value is None.
    @task.external_python(python=IP_PYTHON, expect_airflow=False, multiple_outputs=False)
    def check_next_batch() -> dict:
        # Runs in IP_PYTHON: self-contained, imports happen here.
        from industrial_pulse.mlops.dag_steps import monitor

        return monitor()

    @task.short_circuit
    def retrain_requested(decision: dict) -> bool:
        return bool(decision.get("retrain"))

    trigger = TriggerDagRunOperator(
        task_id="trigger_retraining",
        trigger_dag_id="ip_retraining",
        conf={"reason": "{{ ti.xcom_pull(task_ids='check_next_batch')['reason'] }}"},
        wait_for_completion=False,
    )
    decision = check_next_batch()
    retrain_requested(decision) >> trigger


ip_monitor()
