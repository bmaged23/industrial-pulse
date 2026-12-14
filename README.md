<a id="top"></a>

![IndustrialPulse: predictive maintenance for turbofan engines](docs/images/banner.png)

<div align="center">

**How many flight cycles does each engine have left, and why does the model think so?**

Built by **Bola Maged**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/bola-maged-012a3b425/) · [GitHub](https://github.com/bmaged23)

[![CI](https://github.com/bmaged23/industrial-pulse/actions/workflows/ci.yml/badge.svg)](https://github.com/bmaged23/industrial-pulse/actions/workflows/ci.yml)
[![Security](https://github.com/bmaged23/industrial-pulse/actions/workflows/security.yml/badge.svg)](https://github.com/bmaged23/industrial-pulse/actions/workflows/security.yml)
[![Release](https://img.shields.io/github/v/release/bmaged23/industrial-pulse?label=release)](https://github.com/bmaged23/industrial-pulse/releases)
[![Docker Hub](https://img.shields.io/docker/v/bmaged23/industrial-pulse?sort=semver&label=docker%20hub)](https://hub.docker.com/r/bmaged23/industrial-pulse)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

[**Case study**](https://bmaged23.github.io/industrial-pulse/) · [Demo](#demo) · [Results](#results) · [Monitoring](#monitoring) · [Run it](#run-it) · [API](#api) · [Docker](#docker) · [CI/CD](#cicd) · [About me](#about-me)

</div>

A complete predictive maintenance system, not only a model: live streaming, a web console for the engineer,
retraining that a person approves, monitoring, and tests that kill parts of it to check nothing is lost.
Built on NASA's **simulated** C-MAPSS data as a research prototype.

**Read the [engineering case study](https://bmaged23.github.io/industrial-pulse/):** the architecture, the decisions and trade-offs, and what failed.

## Highlights

| **14.9 to 25.1** | **0 lost** | **55 ms** | **51 → 29** |
|:---:|:---:|:---:|:---:|
| cycles of error (RMSE) on the official test, by subset | events lost or stored twice in 5 failure tests | typical delay from sensor to stored result with Kafka, at 15 events/s | error on new engines after retraining |

## Try it in your browser

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/bmaged23/industrial-pulse)

This starts the whole system on a GitHub cloud computer, using your own free Codespaces hours. Nothing to
install. The first start takes several minutes. When the terminal shows a username and password, open the
**Ports** tab, open port 8000, add `/ui/` to the address, sign in, then press **Play** on the Simulator page.

## Demo

A 2-minute recording of the real console, with no programming needed. An engineer gets a warning, opens the
worst engine, reads its likely range, charts and the reasons behind the estimate, and records an inspection. Then
they ask for a new model. It is judged on 15 engines that neither model learned from, passes all 7 safety checks,
and goes live after approval without a restart.

[![Screen recording of an engineer using the console. Click to watch the full 2-minute demo](docs/images/demo/engineer_console_tour.gif)](https://bmaged23.github.io/industrial-pulse/demo/)

[**▶ Watch the full 2-minute demo**](https://bmaged23.github.io/industrial-pulse/demo/) (plays in your browser; the preview above is the first 34 seconds) · [**Step-by-step guide with pictures**](docs/guides/how-to-use.md) · [Technical console guide](docs/guides/engineer-console.md)

## How it works

Each engine is a simulated turbofan that reports 21 sensors after every flight ([data card](docs/cards/data-card.md)):

![The monitored turbofan engine and the eight places its 21 sensors measure](docs/images/engine/turbofan_sensors.gif)

![Animated diagram: engine readings flow through the live stream to the models, the database and the engineer's screen](docs/images/architecture/data_flow.svg)

## Results

| Question | Measured answer | Details |
|---|---|---|
| Which model predicts remaining life best? | XGBoost on FD001 and FD003, Transformer on FD002 and FD004 | [remaining life](docs/evaluation/remaining-life.md) |
| Can it warn early without labels? | Only moderately; pseudo-labels did not help | [anomaly detection](docs/evaluation/anomaly-detection.md) |
| Are large pretrained models better? | No, and they are far larger | [foundation models](docs/evaluation/foundation-models.md) |
| Does retraining help when conditions change? | Yes, the error falls from 51 to about 29 | [retraining](docs/evaluation/retraining.md) |
| Kafka or plain HTTP? | Similar capacity; Kafka answers sooner and loses nothing under overload | [streaming](docs/evaluation/streaming-and-failures.md) |

![Official test error by subset](docs/images/charts/remaining_life_test.gif)

<details>
<summary><b>Learning curves, retraining and load test charts</b></summary>

![Training loss and validation error per epoch](docs/images/charts/training_curves_fd001.gif)

![Error on new engines over time under three retraining policies](docs/images/charts/retraining_error_over_time.gif)

![Kafka against HTTP: capacity, delay and overload](docs/images/charts/streaming_load_test.gif)
</details>

Splits are by engine, never by row. The official test was scored once per frozen model.
[All evaluations](docs/evaluation/README.md)

## Monitoring

The whole pipeline is watched live: Prometheus collects the numbers from the API and every worker, and Grafana
shows request rate, latency, delay from sensor to stored result, worker outcomes, predictions per second and errors.

![Grafana dashboard with live traffic](docs/images/monitoring/grafana_dashboard.png)

```bash
docker compose --profile monitoring up -d   # then open http://127.0.0.1:3000
```

[Monitoring guide](docs/guides/monitoring.md)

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

| Image on Docker Hub | What it runs | Download | Size on disk |
|---|---|---|---|
| [**bmaged23/industrial-pulse**](https://hub.docker.com/r/bmaged23/industrial-pulse) | API, engineer console, workers, dashboard | 1.06 GB | 2.73 GB |
| [**bmaged23/industrial-pulse-airflow**](https://hub.docker.com/r/bmaged23/industrial-pulse-airflow) | retraining pipelines | 1.77 GB | 5.05 GB |

To use the published images instead of building them:

```bash
docker pull bmaged23/industrial-pulse:0.2.6
docker pull bmaged23/industrial-pulse-airflow:0.2.6
docker tag bmaged23/industrial-pulse:0.2.6 industrial-pulse:local
docker tag bmaged23/industrial-pulse-airflow:0.2.6 industrial-pulse-airflow:local
cp .env.example .env              # replace every password
docker compose up -d
```

PostgreSQL, Kafka and Redis come from [`compose.yaml`](compose.yaml). [Docker guide](docs/guides/docker.md)

## Settings

Passwords, keys and ports live in `.env`; model and release settings in [`configs/`](configs/README.md).
[Settings guide](docs/guides/settings.md)

## Testing

Unit, integration, end-to-end, load and failure tests are in [`tests/`](tests/README.md).

## CI/CD

| When | What runs |
|---|---|
| Every push to `main` and every pull request | lint, type checks and the full test suite with at least 80% coverage ([CI](.github/workflows/ci.yml)); a dependency audit and a secret scan ([Security](.github/workflows/security.yml)), also weekly |
| Every version tag | the [release pipeline](docs/guides/docker.md#how-a-release-is-published): both images are built from source, started and smoke-tested, checked to have exactly the model library versions in `uv.lock`, and scanned for vulnerabilities. Only then are they pushed to Docker Hub, with a [GitHub release](https://github.com/bmaged23/industrial-pulse/releases) and SBOMs |

The library check matters because a model trained in the Airflow image is served by the app image. Before the
first release, the new checks found two real problems: the Airflow image had numpy 1.26 while the app had 2.2,
and PyTorch 2.8 had a known flaw that lets a malicious model file run code. Both are fixed in `0.2.6`.

## Project structure

```text
src/industrial_pulse/   application code (data, training, API, streaming, console, MLOps)
airflow/                retraining pipelines (Airflow DAGs)
configs/                training and release settings
scripts/                training, report and release-check scripts
tests/                  unit, integration, end-to-end, load and failure tests
results/                output of every experiment
docs/                   guides, evaluation pages, model and data cards, case study, images
infra/                  Airflow image, Postgres, Prometheus and Grafana setup
migrations/             database schema changes
data/                   data manifests and DVC pointers (the data itself is downloaded)
dashboard/              older internal Streamlit view
.github/workflows/      CI, security checks, benchmarks and the release pipeline
.devcontainer/          GitHub Codespaces setup
```

## About me

**Bola Maged**, AI Engineer. I build and deploy AI systems: machine learning, computer vision, LLM and RAG
systems and multilingual speech, from preparing data and tuning models to APIs and deployment.

[LinkedIn](https://www.linkedin.com/in/bola-maged-012a3b425/) · [GitHub @bmaged23](https://github.com/bmaged23) · [My other projects](https://github.com/bmaged23?tab=repositories)

Code: [MIT licence](LICENSE). The C-MAPSS data has its own terms ([data card](docs/cards/data-card.md)).

<div align="right"><a href="#top">Back to top</a></div>
