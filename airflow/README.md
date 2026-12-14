# Retraining pipelines (Airflow)

[Back to the main README](../README.md)

The DAGs in [`dags/`](dags/) run in the `industrial-pulse-airflow` image ([Dockerfile](../infra/airflow/Dockerfile)).
Every task that runs project code runs in the application's own environment, `/opt/ip-venv`, installed from
`uv.lock` with exactly the same library versions as the app image; only the small yes/no decisions and the
triggers run in Airflow's own Python. It is separate because Airflow 3.0 needs older versions of SQLAlchemy,
pandas and pyarrow than the application does.

| DAG | Started by | What it does |
|---|---|---|
| `ip_engineer_retraining` | the console's **Request retraining** button | trains a candidate with the release recipe, compares it with the live model on 15 hold-out engines that neither model learned from, records the checks and waits for the engineer |
| `ip_engineer_promotion` | the console's **Approve** button | puts the approved model live with a canary check and automatic rollback; the API and the stream worker switch without a restart |
| `ip_monitor` | its schedule | checks each new batch of data for drift and performance; asks for retraining only when enough newly labelled engines exist and the cooldown has passed |
| `ip_periodic` | its schedule | the periodic strategy: the same rules, then the same retraining pipeline |
| `ip_retraining` | `ip_monitor` or `ip_periodic` | snapshots and validates the data, trains a fresh candidate, compares it with the live model, and promotes it only if every check passes (health check, canary replay, rollback) |

The two engineer DAGs are in [`ip_engineer_retraining.py`](dags/ip_engineer_retraining.py); the others have a file
each. Their state lives in the application database, so the console shows progress without talking to Airflow.

`ip_monitor`, `ip_periodic` and `ip_retraining` drive the retraining-strategy scenario. They stay paused until you
switch them on, and need that scenario created once first; without it, their first task stops and names the
command. In the Compose stack:

```bash
docker compose exec airflow /opt/ip-venv/bin/industrial-pulse mlops init --config /app/configs/mlops/policies.yaml
```

Keep the full path: the plain `industrial-pulse` in the Airflow container belongs to Airflow's own Python, which
does not have the model libraries.

- How the console uses them: [engineer console guide](../docs/guides/engineer-console.md)
- How the retraining strategies compare: [retraining evaluation](../docs/evaluation/retraining.md)
- The tests that load every DAG: [`tests/unit/test_airflow_dags.py`](../tests/unit/test_airflow_dags.py); the release
  pipeline also loads them inside the built image, creates the scenario there with the command above, and runs
  `ip_monitor`, `ip_periodic` and `ip_retraining` on synthetic data until the new model is live ([`scripts/ci/airflow_dag_runs.py`](../scripts/ci/airflow_dag_runs.py))
