# Settings

[Back to the main README](../../README.md)

## `.env`: secrets and ports

Copy `.env.example` to `.env` and replace every value. `.env` is ignored by git and must never be committed.

| Variable | What it is |
|---|---|
| `POSTGRES_PASSWORD` | database administrator password |
| `APP_DB_NAME`, `APP_DB_USER`, `APP_DB_PASSWORD` | the application's database and account |
| `MLFLOW_DB_PASSWORD` | database account for MLflow |
| `AIRFLOW_DB_PASSWORD` | database account for Airflow |
| `AIRFLOW_USER`, `AIRFLOW_PASSWORD` | account the console uses to start retraining |
| `GRAFANA_ADMIN_PASSWORD` | Grafana `admin` password |
| `API_KEY` | optional; programs must send it as `X-API-Key` |
| `METRICS_TOKEN` | optional; protects `/metrics`, Prometheus sends it automatically |
| `API_PORT`, `DASHBOARD_PORT`, `GRAFANA_PORT`, `AIRFLOW_PORT` | ports on your machine (localhost only) |
| `COOKIE_SECURE` | `1` when the console is served over HTTPS |

## `compose.yaml`: services

Which containers run, their CPU and memory limits, and the optional profiles `monitoring`, `mlops` and `tools`.

## `configs/`: how models are built

See [configs/README.md](../../configs/README.md).
