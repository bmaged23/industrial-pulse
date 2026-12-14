# Docker guide

[Back to the main README](../../README.md)

## Published images

- [bmaged23/industrial-pulse](https://hub.docker.com/r/bmaged23/industrial-pulse)
- [bmaged23/industrial-pulse-airflow](https://hub.docker.com/r/bmaged23/industrial-pulse-airflow)

Tags: `0.2.7` (newest, also `latest`), `0.2.6`, `0.2.5`, `0.2.4`, `0.2.3`, `0.2.2`, `0.2.1`, `0.2.0` and `0.1.0`. How to run them instead of building: see the [main README](../../README.md#docker).

### How a release is published

Releases are published by GitHub Actions ([`.github/workflows/release.yml`](../../.github/workflows/release.yml)),
not by hand. Pushing a version tag such as `v0.2.6` runs, in order:

1. the same lint, type and test checks as CI, and a check that the package and the docs name that
   version;
2. a build of both images from source;
3. a start-up smoke test of each image (the app serves the console; every Airflow DAG loads), and a real
   run of the three scheduled retraining DAGs inside the Airflow image on synthetic data, ending with the
   new model live ([`scripts/ci/airflow_dag_runs.py`](../../scripts/ci/airflow_dag_runs.py));
4. a check that each image's model libraries (numpy, pandas, scikit-learn, LightGBM, PyTorch and others)
   are exactly the versions in `uv.lock` ([`scripts/ci/check_image_libs.py`](../../scripts/ci/check_image_libs.py)),
   because a model trained in the Airflow image is loaded by the app image;
5. a vulnerability scan (Trivy), which stops the release on any fixable high or critical finding. It
   covers all of the app image, and all of the Airflow image except Apache Airflow's own bundled
   packages: those are listed on every run and are fixed by upgrading Airflow;
6. only then: both images pushed to Docker Hub (version tag and `latest`), and a GitHub release with their
   SBOMs.

"Run workflow" on the Release workflow is a dry run of steps 1 to 5 plus a Docker Hub sign-in check. The
workflow needs two repository secrets, `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` (a Docker Hub personal
access token with Read & Write). Versions up to `0.2.5` were pushed by hand; from `0.2.6` on, every version comes from this workflow.

## Images

| Image | Dockerfile | Size on disk | Used by |
|---|---|---|---|
| `industrial-pulse:local` | [`Dockerfile`](../../Dockerfile) (multi-stage, pinned base, non-root user) | 2.73 GB | api, worker, outbox, explainer, dashboard, setup jobs |
| `industrial-pulse-airflow:local` | [`infra/airflow/Dockerfile`](../../infra/airflow/Dockerfile) | 5.05 GB | airflow |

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
