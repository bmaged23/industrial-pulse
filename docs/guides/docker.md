# Docker guide

[Back to the main README](../../README.md)

## Published images

- [bmaged23/industrial-pulse](https://hub.docker.com/r/bmaged23/industrial-pulse)
- [bmaged23/industrial-pulse-airflow](https://hub.docker.com/r/bmaged23/industrial-pulse-airflow)

Tags: `0.2.5` (newest, also `latest`), `0.2.4`, `0.2.3`, `0.2.2`, `0.2.1`, `0.2.0` and `0.1.0`. How to run them instead of building: see the [main README](../../README.md#docker).

## Images

| Image | Dockerfile | Size on disk | Used by |
|---|---|---|---|
| `industrial-pulse:local` | [`Dockerfile`](../../Dockerfile) (multi-stage, pinned base, non-root user) | 3.9 GB | api, worker, outbox, explainer, dashboard, setup jobs |
| `industrial-pulse-airflow:local` | [`infra/airflow/Dockerfile`](../../infra/airflow/Dockerfile) | 6.7 GB | airflow |

## Services

| Service | Role | Address on your machine |
|---|---|---|
| api | REST API and engineer console | `http://127.0.0.1:8000` |
| worker | scores events from Kafka | |
| outbox | publishes stored results to Kafka | |
| explainer | computes explanations | |
| dashboard | internal Streamlit view | `http://127.0.0.1:8501` |
| airflow | retraining pipelines | `http://127.0.0.1:8080` |
| postgres, kafka, redis | storage, events, cache | |
| migrate, bootstrap, topics | one-off setup jobs | |
| prometheus, grafana (`monitoring` profile) | metrics and dashboard | `http://127.0.0.1:3000` |
| mlflow (`mlops` profile) | experiment tracking | |

## Commands

```bash
docker compose up -d --build                  # start
docker compose up -d --scale worker=4         # more Kafka workers
docker compose --profile monitoring up -d     # add Grafana
docker compose logs -f api worker             # follow logs
docker compose down                           # stop (data is kept)
```

Allow about 15 GB of free disk for the images and data.
