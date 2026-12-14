# IndustrialPulse Airflow

![IndustrialPulse: predictive maintenance for turbofan engines](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/banner.png)

**The retraining pipelines of IndustrialPulse.** When new engine data arrives, Airflow trains a new model,
tests it against the one in use, waits for an engineer's approval, and only then switches over.
Main image (API, console, workers): [`bmaged23/industrial-pulse`](https://hub.docker.com/r/bmaged23/industrial-pulse).

**[Read the engineering case study](https://bmaged23.github.io/industrial-pulse/)**: the architecture, the decisions and trade-offs, and what failed.

## The pipeline

![Request, train, check, approve, go live](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/architecture/retraining_pipeline.gif)

## The seven release checks

A new model goes to the engineer only if **every** line passes.

| Check | Limit |
|---|---|
| Prediction error (RMSE) not worse | at most +5% |
| NASA risk score not worse | at most +10% |
| Early-warning recall kept | drop of at most 0.02 |
| Live and offline predictions match | difference of at most 0.00001 |
| Speed within budget | at most 1.5 × the current model |
| Model size within budget | at most 100 MB |
| Training time within budget | at most 900 s |

In one real run the NASA score came out 10.8% worse than the live model, so the candidate was rejected and
the old model stayed in use.

This is what the engineer sees:

![Release check results in the console](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/tour/step-17.png)

![Approve or reject buttons](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/tour/step-18.png)

## Pipelines (DAGs)

| DAG | Starts when | What it does |
|---|---|---|
| `ip_engineer_retraining` | the engineer presses Start retraining | trains a candidate and records the checks |
| `ip_engineer_promotion` | the engineer presses Approve | canary test, switch, roll back on failure |
| `ip_retraining` | triggered by the two below | full pipeline: snapshot, validate, train, evaluate, register, promote |
| `ip_monitor` | on a schedule you set (`IP_MONITOR_SCHEDULE`) | watches for drift and asks for retraining |
| `ip_periodic` | weekly (`IP_PERIODIC_SCHEDULE`) | retrains on a timetable |

The first two are ready from the start. The others stay paused until you switch them on in Airflow, and need
their retraining scenario created once first:

```bash
docker compose exec airflow /opt/ip-venv/bin/industrial-pulse mlops init --config /app/configs/mlops/policies.yaml
```

Keep the full path: the plain `industrial-pulse` in this image belongs to Airflow's own Python, which does not
have the model libraries.

## Does retraining help?

Yes, when conditions change. On engines from a new operating condition the error fell from 51 to about 29 cycles.
Retraining only on drift was as accurate as retraining on a timetable, but used 2.6 times more training time.

![Error on new engines over time under three retraining policies](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/charts/retraining_error_over_time.gif)

![Training cost per policy](https://raw.githubusercontent.com/bmaged23/industrial-pulse/main/docs/images/charts/retraining_cost.gif)

## Inside the image

| Detail | Value |
|---|---|
| Base | `apache/airflow:3.0.6-python3.12` |
| Project code | in its own virtualenv, `/opt/ip-venv` (CPU PyTorch) |
| DAGs | `/opt/airflow/dags` |
| Configs | `/app/configs` |
| Port | 8080 |
| Size | 1.77 GB download, 5.05 GB on disk |

## Settings

| Variable | Purpose |
|---|---|
| `AIRFLOW_USER`, `AIRFLOW_PASSWORD` | the account the console uses |
| `DATABASE_URL` | the application database |
| `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN` | Airflow's own database |
| `RELEASES_DIR`, `INDUSTRIAL_PULSE_DATA` | shared volumes with the main image |
| `RELEASE_CONFIG` | how a candidate is trained and checked |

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
