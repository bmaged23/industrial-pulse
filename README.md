<a id="top"></a>

![IndustrialPulse: predictive maintenance for turbofan engines](docs/images/banner.png)

<div align="center">

**How many flight cycles does each engine have left, and why does the model think so?**

[![CI](https://github.com/bmaged23/industrial-pulse/actions/workflows/ci.yml/badge.svg)](https://github.com/bmaged23/industrial-pulse/actions/workflows/ci.yml)
[![Security](https://github.com/bmaged23/industrial-pulse/actions/workflows/security.yml/badge.svg)](https://github.com/bmaged23/industrial-pulse/actions/workflows/security.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

[Demo](#demo) · [Results](#results) · [Run it](#run-it) · [API](#api) · [Docker](#docker) · [About me](#about-me)

</div>

A complete predictive maintenance system, not only a model: live streaming, a web console for the engineer,
retraining that a person approves, monitoring, and tests that kill parts of it to check nothing is lost.
Built on NASA's **simulated** C-MAPSS data as a research prototype.

## Highlights

| **14.9 to 25.1** | **0 lost** | **55 ms** | **51 → 29** |
|:---:|:---:|:---:|:---:|
| cycles of error (RMSE) on the official test, by subset | events lost or stored twice in 5 failure tests | typical delay from sensor to stored result with Kafka, at 15 events/s | error on new engines after retraining |

## Demo

![Engineer console tour: sign-in, fleet, engine, retraining approval, model and activity pages](docs/images/demo/engineer_console_tour.gif)

The engineer sees remaining life and a warning score per engine, gets each prediction explained in plain words,
handles alerts and approves retraining. [Console guide](docs/guides/engineer-console.md)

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

<details>
<summary><b>The monitored engine and its 21 sensors</b></summary>

![Schematic of the simulated turbofan with the places its sensors measure](docs/images/engine/turbofan_sensors.png)

[Data card](docs/cards/data-card.md)
</details>

## Results

| Question | Measured answer | Details |
|---|---|---|
| Which model predicts remaining life best? | XGBoost on FD001 and FD003, Transformer on FD002 and FD004 | [remaining life](docs/evaluation/remaining-life.md) |
| Can it warn early without labels? | Only moderately; pseudo-labels did not help | [anomaly detection](docs/evaluation/anomaly-detection.md) |
| Are large pretrained models better? | No, and they are far larger | [foundation models](docs/evaluation/foundation-models.md) |
| Does retraining help when conditions change? | Yes, the error falls from 51 to about 29 | [retraining](docs/evaluation/retraining.md) |
| Kafka or plain HTTP? | Similar capacity; Kafka answers sooner and loses nothing under overload | [streaming](docs/evaluation/streaming-and-failures.md) |

![Official test error by subset](docs/images/charts/remaining_life_test.png)

<details>
<summary><b>Learning curves, retraining and load test charts</b></summary>

![Training loss and validation error per epoch](docs/images/charts/training_curves_fd001.png)

![Error on new engines over time under three retraining policies](docs/images/charts/retraining_error_over_time.png)

![Kafka against HTTP: capacity, delay and overload](docs/images/charts/streaming_load_test.png)
</details>

Splits are by engine, never by row. The official test was scored once per frozen model.
[All evaluations](docs/evaluation/README.md)

## Run it

```bash
cp .env.example .env              # replace every password
docker compose up -d --build      # first start downloads the data and trains the model
docker compose exec api industrial-pulse users add --username engineer1 --name 'Engineer One' --engine 'FD001/test/00*'
```

Then open `http://127.0.0.1:8000/ui/`.

## API

Predict, engines, explanations, alerts, replay, retraining and health endpoints, with interactive
documentation at `/docs`. [API guide](docs/guides/api.md)

<details>
<summary><b>A real answer from <code>POST /v1/predict</code></b></summary>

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
</details>

## Docker

Two images built from this repository (app 3.9 GB, Airflow 6.7 GB), run with PostgreSQL, Kafka and Redis by
[`compose.yaml`](compose.yaml). Not yet published on Docker Hub. [Docker guide](docs/guides/docker.md)

## Settings

Passwords, keys and ports live in `.env`; model and release settings in [`configs/`](configs/README.md).
[Settings guide](docs/guides/settings.md)

## Monitoring and testing

Prometheus and Grafana come with `--profile monitoring` ([monitoring guide](docs/guides/monitoring.md)).
Unit, integration, end-to-end, load and failure tests are in [`tests/`](tests/README.md).

<details>
<summary><b>Grafana dashboard</b></summary>

![Grafana dashboard](docs/images/monitoring/grafana_dashboard.png)
</details>

<details>
<summary><b>Project structure</b></summary>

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
</details>

## Honest limits

- The data is simulated. Nothing here says how a real engine behaves.
- Models were compared with 3 seeds; differences under about 1 RMSE are not meaningful.
- Load tests ran once per setting on one laptop; repeated capacity figures differ by up to 30 %.
- The early-warning label is a stand-in (30 cycles or less remaining), not a recorded fault.

[Model card](docs/cards/model-card.md)

## About me

**Bola Maged** · [GitHub @bmaged23](https://github.com/bmaged23)

Code: [MIT licence](LICENSE). The C-MAPSS data has its own terms ([data card](docs/cards/data-card.md)).

<div align="right"><a href="#top">Back to top</a></div>
