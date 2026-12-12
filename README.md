# IndustrialPulse

Predictive maintenance on the NASA C-MAPSS turbofan data: remaining-useful-life (RUL) models, anomaly
detection with pseudo-labels, explanations, a streaming service with a dashboard, and a retraining
lifecycle with release gates. **A research prototype on simulated data.** See `STATUS.md` for what is done
and what is not.

## What is here

| Part | Where | Run it |
|---|---|---|
| Data fetch, validation, split | `src/industrial_pulse/data/` | `industrial-pulse data fetch`, `data prepare` |
| RUL models (tabular and LSTM/Transformer) | `src/industrial_pulse/training/` | `industrial-pulse train rul --config configs/rul/...` |
| Anomaly and pseudo-label study | `training/anomaly_experiment.py` | `industrial-pulse experiment anomaly --config configs/anomaly/...` |
| Explanations (SHAP, LIME, permutation, PDP, Integrated Gradients, occlusion); results in [`docs/explanations.md`](docs/explanations.md) | `src/industrial_pulse/xai/` | `industrial-pulse explain --config configs/xai/default.yaml --rul-run <run> --seq-run <run>` |
| Streaming (Kafka, outbox, workers), API, dashboard | `streaming/`, `api/`, `dashboard/` | `docker compose up` (run and benchmarked 2026-12-12, see below) |
| Engineer console (HTML + HTMX; sign-in, scoped engines, alerts, explanations, retraining with Airflow) | `src/industrial_pulse/web/`, `airflow/dags/ip_engineer_retraining.py` | `http://127.0.0.1:8000/ui/`, see [`docs/engineer-console.md`](docs/engineer-console.md) |
| Retraining policies, gates, releases, Airflow DAGs | `src/industrial_pulse/mlops/`, `airflow/` | `industrial-pulse experiment retraining --config configs/mlops/policies.yaml` |
| CI/CD | `.github/workflows/` | runs on GitHub on every push (CI and Security green on `25ec2b1`) |

## Results in one paragraph

On validation engines the Transformer is the best RUL model on all four subsets (RMSE 22.4 on FD001 to 31.2 on FD004). On the official test (frozen models, scored once) that held only for the multi-condition subsets FD002 and FD004 (RMSE 25.1 and 24.8); XGBoost was best on FD001 (14.9) and FD003 (17.0). Per-regime normalisation helps a lot on multi-condition data (FD002 RMSE 27.7 vs 32.7). Unsupervised detectors reach only 0.64 to 0.76 average precision for early warning, and pseudo-labels did not beat using the revealed labels alone (they hurt on FD003 and FD004). Under an operating-condition shift, retraining cuts error on the new engines from 51 to about 29 RMSE; periodic and drift-triggered retraining are equally accurate, and drift-triggered costs more training time. Details and sources: [`docs/results.md`](docs/results.md), [`docs/retraining-results.md`](docs/retraining-results.md), [`docs/foundation-models-rul.md`](docs/foundation-models-rul.md).

## Foundation models vs. our LSTM/Transformer (RUL)

We also tested pretrained time-series foundation models (Timestral 209M, Chronos-2, TimesFM 3.0), frozen, with LoRA and fully fine-tuned, on FD001 and FD002 validation. None beat the Transformer. The best was fully fine-tuned Chronos-2, at 23.37 / 27.53 RMSE against the Transformer's 22.37 / 25.79, and it is about 450 times larger. We keep the Transformer. Full table, setup and caveats: [`docs/foundation-models-rul.md`](docs/foundation-models-rul.md).

## Engineer console

A simple web console for the engineer responsible for a set of engines. It shows remaining life and the
early-warning score per engine, explains a prediction in plain words, handles alerts and streaming replays,
and requests retraining. It serves the Task 1 Transformer (validation RMSE 21.8 on FD001), explained with
Integrated Gradients. Apache Airflow does the retraining, and the engineer approves the result before it
goes live. It uses sign-in, per-engine access, CSRF protection, a strict CSP and an audit log. Details:
[`docs/engineer-console.md`](docs/engineer-console.md).

![Engine page](docs/images/console/engine.png)

## Quick start

```bash
uv sync                                  # Python 3.12, CPU PyTorch
uv run pytest -q -m "not real_data"      # unit and integration tests
uv run industrial-pulse data fetch && uv run industrial-pulse data prepare
```

Training on all subsets is slow on a laptop. The longer runs used Kaggle CPU and a Colab T4; `benchmarks/kaggle_runner.py` adds timestamped stage logs and a resource monitor to those notebooks.

## Streaming: Kafka vs synchronous HTTP

Measured on the Docker stack (details, method and incidents in [`docs/streaming-benchmark.md`](docs/streaming-benchmark.md)):

![Capacity, steady-load latency and overload](docs/images/streaming_benchmark.png)

- Similar capacity on equal compute (28 to 36 events/s for two Kafka workers, 32 to 35 for two API processes); Kafka scales out by adding workers (18.6, 27.9 and 45.9 events/s with 1, 2 and 4).
- At 15 events/s Kafka's median latency is 55 ms against 328 ms for HTTP. At 60 events/s Kafka accepts all 3,600 events and catches up 48 s later; the HTTP clients are held back to 2,124.
- Worker killed, broker killed, database down, bad/late/duplicate messages and a replayed batch: no event lost or stored twice.
- The benchmark found four serving problems, including a missing index that made each event slower as the table grew (19 to 29 events/s once fixed).

## Monitoring

Set `GRAFANA_ADMIN_PASSWORD` in `.env`, run `docker compose --profile monitoring up -d`, and open `http://127.0.0.1:3000`. Prometheus reads the API (both processes) and every Kafka worker, and Grafana shows the dashboard below. Alert rules are evaluated in Prometheus; nothing is sent to a pager or chat.

![Grafana dashboard during 10 events/s on each path](docs/images/grafana_dashboard.png)

*Checked on 2026-12-12 with 10 events/s on each path on one laptop. It shows that the charts work; it is not a benchmark.*

## Honest limits

Simulated data; 3 seeds; the official test was scored once per frozen run; the Kafka benchmark ran once per configuration on one laptop, and repeated capacity measurements differ by up to 30 % (see [`docs/streaming-benchmark.md`](docs/streaming-benchmark.md)). See [`docs/model-card.md`](docs/model-card.md) and [`docs/data-card.md`](docs/data-card.md).

Code licence: [MIT](LICENSE). The C-MAPSS data has its own terms (see `docs/data-card.md`).
