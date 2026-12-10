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
| Streaming (Kafka, outbox, workers), API, dashboard | `streaming/`, `api/`, `dashboard/` | `docker compose up` (not yet verified) |
| Engineer console (HTML + HTMX; sign-in, scoped engines, alerts, explanations, retraining with Airflow) | `src/industrial_pulse/web/`, `airflow/dags/ip_engineer_retraining.py` | `http://127.0.0.1:8000/ui/`, see [`docs/engineer-console.md`](docs/engineer-console.md) |
| Retraining policies, gates, releases, Airflow DAGs | `src/industrial_pulse/mlops/`, `airflow/` | `industrial-pulse experiment retraining --config configs/mlops/policies.yaml` |
| CI/CD | `.github/workflows/` | written; has not run on GitHub |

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

## Honest limits

Simulated data; 3 seeds; the official test was scored once per frozen run; Compose, Kafka benchmark and failure scenarios have not been run; nothing has run in CI. See [`docs/model-card.md`](docs/model-card.md) and [`docs/data-card.md`](docs/data-card.md).

Code licence: [MIT](LICENSE). The C-MAPSS data has its own terms (see `docs/data-card.md`).
