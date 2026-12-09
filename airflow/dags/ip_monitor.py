"""Airflow DAG `ip_monitor`: one arrival batch per run (drift, matured performance, eligibility).

Drift triggers an investigation, never a promotion: a retraining run is requested only when
enough newly labelled complete engines exist, the cooldown elapsed and no run holds the lock;
otherwise the trigger stays pending and monitoring continues. The retraining itself is a
separate DAG (`ip_retraining`).
"""

from __future__ import annotations

import os
from datetime import datetime

from industrial_pulse.mlops.airflow_support import (
    BASE_DIR,
    DATA_DIR,
    DEFAULT_ARGS,
    TriggerDagRunOperator,
    dag,
    load_cfg,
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
    @task
    def check_next_batch() -> dict:
        from industrial_pulse.mlops.service import monitor_step

        return monitor_step(load_cfg(), DATA_DIR, BASE_DIR)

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
