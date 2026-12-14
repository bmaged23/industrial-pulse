# IndustrialPulse

![IndustrialPulse: predictive maintenance for turbofan engines](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/banner.png)

**How many flight cycles does each engine have left, and why does the model think so?**

IndustrialPulse predicts the remaining life of turbofan engines, warns early and explains each prediction.
It is a complete system: live streaming, a web console for the engineer, retraining that a person approves,
and monitoring. Companion image for retraining: [`bmaged23/industrial-pulse-airflow`](https://hub.docker.com/r/bmaged23/industrial-pulse-airflow).

**[Read the engineering case study](https://bmaged23.github.io/industrial-pulse/)**: the architecture, the decisions and trade-offs, and what failed.

| **14.9 to 25.1** | **0 lost** | **55 ms** | **51 → 29** |
|:---:|:---:|:---:|:---:|
| cycles of error (RMSE) on the official test | events lost or stored twice in 5 failure tests | typical delay with Kafka at 15 events/s | error on new engines after retraining |

## See it working

[![The full 2-minute screen recording of an engineer using the console. Click for the sharp 1080p video](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/demo/engineer_console_tour.gif)](https://bmaged23.github.io/industrial-pulse/demo/)

**[▶ Watch the sharp 1080p video](https://bmaged23.github.io/industrial-pulse/demo/)** (pause, full screen)

## How it works

![Engine readings flow through the live stream to the models, the database and the engineer](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/architecture/data_flow.gif)

## What is in this image

One image, several jobs. The command chooses which one runs.

| Service | Command | What it does |
|---|---|---|
| api (default) | `uvicorn industrial_pulse.api.app:app` | REST API and engineer console |
| worker | `industrial-pulse stream worker` | scores engine readings from Kafka |
| outbox | `industrial-pulse stream outbox` | publishes stored results to Kafka |
| explainer | `industrial-pulse stream explain-worker` | works out which sensors mattered |
| dashboard | `streamlit run dashboard/app.py` | internal overview |
| migrate, bootstrap, topics | one-off | database, data and first model, Kafka topics |

| Detail | Value |
|---|---|
| Base | Python 3.12 slim, pinned by digest |
| Models | CPU PyTorch Transformer, LightGBM early warning |
| User | `app` (uid 10001), not root |
| Ports | 8000 (API and console), 8501 (dashboard) |
| Volumes | `/data`, `/artifacts` |
| Health check | `GET /healthz` |
| Size | 1.06 GB download, 2.73 GB on disk |

## Settings

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL connection |
| `KAFKA_BOOTSTRAP` | Kafka address |
| `REDIS_URL` | cache |
| `RELEASES_DIR`, `INDUSTRIAL_PULSE_DATA` | where models and data are kept |
| `API_KEY` | key that programs send as `X-API-Key` |
| `METRICS_TOKEN` | protects `/metrics` |
| `AIRFLOW_URL`, `AIRFLOW_USER`, `AIRFLOW_PASSWORD` | lets the console start retraining |
| `COOKIE_SECURE`, `SESSION_HOURS` | sign-in cookie and session length |

`compose.yaml` sets these from your `.env` file.

## Quick start

The images need PostgreSQL, Kafka and Redis, so start everything with the project's Compose file.
You need Docker and about 15 GB of free disk.

```bash
git clone https://github.com/bmaged23/industrial-pulse.git
cd industrial-pulse
docker pull bmaged23/industrial-pulse:0.2.7
docker pull bmaged23/industrial-pulse-airflow:0.2.7
docker tag bmaged23/industrial-pulse:0.2.7 industrial-pulse:local
docker tag bmaged23/industrial-pulse-airflow:0.2.7 industrial-pulse-airflow:local
cp .env.example .env        # replace every password
docker compose up -d
```

Create a sign-in (you are asked for a password of at least 10 characters):

```bash
docker compose exec api industrial-pulse users add --username engineer1 --name 'Engineer One' --engine 'FD001/test/00*'
```

| What | Address |
|---|---|
| Engineer console | http://127.0.0.1:8000/ui/ |
| API documentation | http://127.0.0.1:8000/docs |
| Airflow | http://127.0.0.1:8080 |
| Grafana (add `--profile monitoring`) | http://127.0.0.1:3000 |

The first start downloads the NASA data and trains the model, which takes a few minutes.

## Results

Remaining life, official NASA test set, RMSE in cycles (lower is better):

| Subset | Transformer | LSTM | XGBoost / LightGBM |
|---|---:|---:|---:|
| FD001 | 16.99 | 16.85 | **14.93** |
| FD002 | **25.09** | 25.88 | 26.39 |
| FD003 | 19.35 | 17.38 | **16.96** |
| FD004 | **24.80** | 25.98 | 26.73 |

![Official test error by subset](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/charts/remaining_life_test.gif)

![Training loss and validation error per epoch](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/charts/training_curves_fd001.gif)

![Kafka against HTTP: capacity, delay and overload](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/charts/streaming_load_test.gif)

## Monitoring

![Grafana dashboard](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/monitoring/grafana_dashboard.png)

## The monitored engine

![Simulated turbofan and where its 21 sensors measure](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/engine/turbofan_sensors.gif)

## Tags

| Tag | Meaning |
|---|---|
| `0.2.7` | the automatic retraining pipelines (drift watch, weekly check) now work when switched on: they run in the project's own environment, both images include the system library LightGBM needs, and every release now runs them end to end in Airflow |
| `0.2.6` | first version built, tested, security-scanned and published by the release pipeline (SBOMs on the GitHub release), PyTorch 2.10 security fix, system security updates, Airflow image uses exactly the same library versions as the app |
| `0.2.5` | plain message when switching to a new model is interrupted (the old model stays in use), a rolled-back version is no longer shown as live, new demo video |
| `0.2.4` | fairer retraining check (judged on 15 engines neither model learned from), Model page shows the same number as the comparison and updates right after Approve, plain sentence under the early-warning chart |
| `0.2.3` | plain explanations of retraining and the simulator, retrain button greyed out when off, plain error page, warning when readings are stuck |
| `0.2.2` | warning pop-up and alert count, plain message when retraining is unavailable, no negative numbers |
| `0.2.1` | fixes: most urgent engine first, Start fresh waits for queued readings, clearer alarm wording |
| `0.2.0` | console for engineers without programming knowledge: likely range, engine diagram, simulator, Help |
| `0.1.0` | first published version |
| `latest` | newest version (currently 0.2.7) |

## Documentation

- [Source code and main README](https://github.com/bmaged23/industrial-pulse)
- [How to use it, for engineers with no programming experience](https://github.com/bmaged23/industrial-pulse/blob/main/docs/guides/how-to-use.md)
- [Evaluations and measured results](https://github.com/bmaged23/industrial-pulse/blob/main/docs/evaluation/README.md)
- [API guide](https://github.com/bmaged23/industrial-pulse/blob/main/docs/guides/api.md), [Docker guide](https://github.com/bmaged23/industrial-pulse/blob/main/docs/guides/docker.md), [settings](https://github.com/bmaged23/industrial-pulse/blob/main/docs/guides/settings.md)

## Good to know

- A research prototype on NASA's **simulated** C-MAPSS engine data. Not for real maintenance or safety decisions.
- Made to run on your own machine: the ports listen on `127.0.0.1` only. Do not expose it to the internet as it is.
- Passwords and keys are read from your `.env` file; none are stored in the images.
- MIT licence. Built by **Bola Maged**, AI Engineer ([LinkedIn](https://www.linkedin.com/in/bola-maged-012a3b425/), [GitHub](https://github.com/bmaged23)).
