# IndustrialPulse

**Predictive maintenance for turbofan engines: how long does each engine have left, and why does the model think so?**

[![CI](https://github.com/bmaged23/industrial-pulse/actions/workflows/ci.yml/badge.svg)](https://github.com/bmaged23/industrial-pulse/actions/workflows/ci.yml)
[![Security](https://github.com/bmaged23/industrial-pulse/actions/workflows/security.yml/badge.svg)](https://github.com/bmaged23/industrial-pulse/actions/workflows/security.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

IndustrialPulse predicts how many flight cycles a turbofan engine has left before it fails, raises an early
warning, and explains both. It is a complete system, not only a model: live streaming with Kafka, a web console
for the engineer, automated retraining with human approval, monitoring, and tests that kill parts of the system
to check that nothing is lost. It is built on NASA's **simulated** C-MAPSS data as a research prototype.

Built by **Bola Maged** ([@bmaged23](https://github.com/bmaged23)).

![Engineer console tour: sign-in, fleet, engine, retraining approval, model and activity pages](docs/images/demo/engineer_console_tour.gif)

## Contents

| Section | What you find there | Full page |
|---|---|---|
| [The engine](#the-engine) | what is being monitored | [data card](docs/cards/data-card.md) |
| [How it works](#how-it-works) | the parts and how data flows | |
| [Training](#training) | models and learning curves | [training scripts](scripts/README.md) |
| [Evaluation](#evaluation) | measured results | [evaluation pages](docs/evaluation/README.md) |
| [API](#api) | endpoints with a real example | [API guide](docs/guides/api.md) |
| [Engineer console](#engineer-console) | the web UI | [console guide](docs/guides/engineer-console.md) |
| [Docker](#docker) | images and services | [Docker guide](docs/guides/docker.md) |
| [Quick start](#quick-start) and [settings](#settings) | run it | [settings guide](docs/guides/settings.md) |
| [Monitoring](#monitoring) | Grafana dashboard | [monitoring guide](docs/guides/monitoring.md) |
| [Testing](#testing) | unit, load and failure tests | [tests](tests/README.md) |

## The engine

![Schematic of the simulated turbofan with the places its 21 sensors measure](docs/images/engine/turbofan_sensors.png)

Every cycle, each engine reports 3 operating settings and 21 sensors. The four data subsets (FD001 to FD004)
differ in operating conditions (1 or 6) and fault modes (1 or 2). See the [data card](docs/cards/data-card.md).

## How it works

```mermaid
flowchart LR
  S[Engine sensors] --> K[Kafka]
  S --> A[FastAPI]
  K --> W[Stream workers]
  W --> M[Models: remaining life + early warning]
  A --> M
  M --> DB[(PostgreSQL)]
  DB --> UI[Engineer console]
  DB --> X[Explainer worker]
  UI --> AF[Airflow: retrain, check, approve]
  AF --> M
  A --> P[Prometheus and Grafana]
  W --> P
```

## Training

Three model families predict remaining useful life: gradient boosting (XGBoost, LightGBM) on rolling-window
features, and an LSTM and a Transformer on 30-cycle windows. Each sequence model is trained with 3 seeds and
stops early on validation error.

![Training loss and validation error per epoch, LSTM and Transformer on FD001](docs/images/charts/training_curves_fd001.png)

*Thick line: mean of the 3 seeds while all are still training. Thin lines: single seeds.*

```bash
uv run industrial-pulse train rul --config configs/rul/baselines.yaml       # tabular models, FD001
uv run industrial-pulse train rul --config configs/rul/sequence_fd001.yaml  # LSTM and Transformer
```

Longer runs used Kaggle CPU and a Colab T4: see [training scripts](scripts/README.md).

## Evaluation

| Question | Measured answer | Details |
|---|---|---|
| Which model predicts remaining life best? | Official test RMSE in cycles: XGBoost best on FD001 (14.9) and FD003 (17.0); Transformer best on FD002 (25.1) and FD004 (24.8) | [remaining life](docs/evaluation/remaining-life.md) |
| Can it warn early without labels? | Only moderately: average precision 0.64 to 0.76; pseudo-labels did not help | [anomaly detection](docs/evaluation/anomaly-detection.md) |
| What does the model look at? | Sensor 11 is in every model's top 5; the latest 5 cycles matter most | [explanations](docs/evaluation/explanations.md) |
| Are large pretrained models better? | No: the best fine-tuned one scores 23.4 / 27.5 RMSE against the Transformer's 22.4 / 25.8 (validation FD001 / FD002) | [foundation models](docs/evaluation/foundation-models.md) |
| Does retraining help when conditions change? | Yes: error on new engines falls from 51 to about 29 RMSE | [retraining](docs/evaluation/retraining.md) |
| Kafka or plain HTTP? | Similar capacity; at 15 events/s Kafka's median delay is 55 ms against 328 ms; under overload Kafka loses nothing | [streaming](docs/evaluation/streaming-and-failures.md) |
| Does it survive failures? | 5 failure tests: nothing lost, nothing stored twice | [streaming](docs/evaluation/streaming-and-failures.md) |

![Official test error by subset](docs/images/charts/remaining_life_test.png)

![Error on new engines over time under three retraining policies](docs/images/charts/retraining_error_over_time.png)

![Capacity, delay at steady load and behaviour under overload, Kafka and HTTP](docs/images/charts/streaming_load_test.png)

Splits are by engine, never by row. The official test set was scored once per frozen model.

## API

Interactive documentation is at `http://127.0.0.1:8000/docs`. Programs send `X-API-Key`; engineers sign in and
send a bearer token.

| Area | Endpoints |
|---|---|
| Predict | `POST /v1/predict` |
| Engines | `GET /v1/engines`, `GET /v1/engines/{engine}/history` |
| Explain | `GET /v1/predictions/{id}/explanation` |
| Alerts | `GET /v1/alerts`, `POST /v1/alerts/{id}/ack` |
| Replay through Kafka | `POST /v1/replays`, `GET /v1/replays` |
| Model and retraining | `GET /v1/model`, `POST /v1/retraining`, `GET /v1/retraining`, `POST /v1/retraining/{id}/decision` |
| Health and metrics | `GET /healthz`, `GET /readyz`, `GET /metrics` |

A real answer from the running system, after one engine had sent 100 cycles:

```json
{
  "engine_key": "FD001/sim4870/001",
  "cycle": 100,
  "status": "ok",
  "rul_pred": 113.41,
  "anomaly_score": 1.1240092711447976e-07,
  "anomaly_threshold": 0.8896034952590721,
  "release_id": "release-20261210T152841Z-1be66e",
  "history_len": 100,
  "duplicate": false
}
```

Request format and all endpoints: [API guide](docs/guides/api.md).

## Engineer console

Remaining life and warning score per engine, a plain-language explanation of each prediction, alerts, streaming
replays, and retraining that an engineer must approve. Sign-in, per-engine access, CSRF protection, a strict
content security policy and an audit log. Server-rendered HTML with HTMX.

| Fleet overview | One engine |
|---|---|
| ![Fleet overview](docs/images/console/overview.png) | ![Engine page](docs/images/console/engine.png) |

More screens: [console guide](docs/guides/engineer-console.md).

## Docker

| Image | Built from | Size on disk | Purpose |
|---|---|---|---|
| `industrial-pulse` | [`Dockerfile`](Dockerfile) | 3.9 GB | API, console, workers, dashboard, setup jobs |
| `industrial-pulse-airflow` | [`infra/airflow/Dockerfile`](infra/airflow/Dockerfile) | 6.7 GB | retraining pipelines |

[`compose.yaml`](compose.yaml) adds PostgreSQL, Kafka and Redis, plus Prometheus and Grafana on request.
The image is **not yet published on Docker Hub**; today you build it locally. See the
[Docker guide](docs/guides/docker.md) and the prepared [Docker Hub overview](docs/guides/docker-hub-overview.md).

## Quick start

```bash
cp .env.example .env        # then replace every password
docker compose up -d --build
```

Create a sign-in for the console (you are asked for the password):

```bash
docker compose exec api industrial-pulse users add --username engineer1 --name 'Engineer One' --engine 'FD001/test/00*'
```

Open `http://127.0.0.1:8000/ui/`. The first start downloads the data and trains the served model, which takes a
few minutes. Without Docker:

```bash
uv sync                                  # Python 3.12, CPU PyTorch
uv run pytest -q -m "not real_data"
uv run industrial-pulse data fetch && uv run industrial-pulse data prepare
```

## Settings

| File | What it sets |
|---|---|
| `.env` (copy of [`.env.example`](.env.example), never committed) | passwords, API keys, ports |
| [`compose.yaml`](compose.yaml) | which services run and their limits |
| [`configs/`](configs/README.md) | data preparation, model training, explanations, release and retraining rules |

Every variable is explained in the [settings guide](docs/guides/settings.md).

## Monitoring

```bash
docker compose --profile monitoring up -d   # Grafana on http://127.0.0.1:3000
```

![Grafana dashboard during 10 events per second on each path](docs/images/monitoring/grafana_dashboard.png)

## Testing

| Kind | Where | What it checks |
|---|---|---|
| Unit | `tests/unit/` | data, features, metrics, models, gates |
| Integration | `tests/integration/` | API, console, stream processor, retraining |
| End to end | `tests/e2e/` | the whole pipeline on synthetic data |
| Load | `tests/load/` | Kafka against HTTP on the Docker stack |
| Failure | `tests/failure/` | workers, broker and database killed; bad and repeated messages |

See [tests](tests/README.md).

## Project structure

```text
src/industrial_pulse/   application code (data, training, API, streaming, console, MLOps)
airflow/                retraining pipelines
configs/                training and release settings
scripts/                training and report scripts
tests/                  unit, integration, end-to-end, load and failure tests
results/                output of every experiment
docs/                   guides, evaluation pages, model and data cards, images
infra/                  Airflow image, Postgres, Prometheus and Grafana setup
migrations/             database schema changes
dashboard/              older internal Streamlit view
```

## Honest limits

- The data is simulated. Nothing here says how a real engine behaves.
- Models were compared with 3 seeds; differences under about 1 RMSE are not meaningful.
- Load tests ran once per setting on one laptop; repeated capacity figures differ by up to 30 %.
- The early-warning label is a stand-in (30 cycles or less remaining), not a recorded fault.

More in the [model card](docs/cards/model-card.md).

## Licence and author

Code: [MIT](LICENSE). The C-MAPSS data has its own terms (see the [data card](docs/cards/data-card.md)).
Author: **Bola Maged**.
