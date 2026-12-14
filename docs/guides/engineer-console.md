# Engineer console

[Back to the main README](../../README.md)

A web console for the engineer responsible for a set of engines. The page does no heavy work:
FastAPI, Kafka, PostgreSQL and Apache Airflow do it in the backend. It is server-rendered HTML
with [HTMX](https://htmx.org) 2.0.11 (vendored, integrity-checked): there is no JavaScript build step
and no inline script or style.

Open it at `http://127.0.0.1:8000/ui/` after `docker compose up`.

![Engine page](../images/console/engine.png)

## The five tasks in the console

| Task | Where in the console | Backend |
|---|---|---|
| 1. Remaining useful life | Overview (all engines) and engine page (trend chart, hover readout) | stream worker → `/v1/predict` → PostgreSQL |
| 2. Early-warning / anomaly score | Engine page chart with warning and critical lines; Alerts page with "Mark as done" | alert policy (several cycles in a row) |
| 3. Explanations | "Why this prediction?" on the engine page: top reasons in words and an engine diagram (Integrated Gradients on the Transformer) | explainer worker, polled until ready |
| 4. Streaming | Simulator page: Play sends C-MAPSS test engines into Kafka; Kafka / PostgreSQL / model health | Kafka producer, stream worker |
| 5. Retraining | Model page: progress bar with time left, old against new, the 7 release gates, approve or reject | Airflow DAGs `ip_engineer_retraining`, `ip_engineer_promotion` |

## Made for people who do not program

- Plain words: "flights" for cycles, times in the reader's own time zone, and a Help page with the daily routine.
- **Engine diagram:** eight measuring points coloured by how many flights their sensors took off the estimate.
  It shows what moved the model's estimate, not which part is damaged.
- **Likely range** next to every estimate. It is not predicted: it is counted from the model's past errors on
  the 30 validation and held-out engines, for estimates of a similar size (under 30, 30 to 80, over 80
  flights): the 5th and 90th percentile. On the official test engines the truth fell below the lower number
  4 % of the time and above the upper one 12 %. The lower side was made more cautious after seeing test
  results, so treat that figure as optimistic. Healthy engines get only "at least N flights".
- **Warnings:** every page shows a pop-up for the most urgent engine with an open alert, with the same numbers
  as the Overview, and the menu shows how many alerts are still to do. Both refresh every 4 seconds.
- **Start fresh** (Simulator) erases the readings, estimates and alerts of the signed-in engineer's engines
  so that Play shows them arriving again. It refuses while readings are still being sent or wait in Kafka, so that a
  history is never rebuilt from the middle. It is a demo control and does not belong in a real system.

## Access control

- Accounts are created on the command line only: `industrial-pulse users add --username <login> --name "<full name>" --engine 'FD001/test/00*'`
  (the password is typed at a hidden prompt). Each engineer sees and acts only on the engines their patterns match.
  Other engines return 404, not 403, so their names are not revealed.
- Passwords are hashed with scrypt. Five failed sign-ins lock the account for 15 minutes.
  Sessions last 8 hours (`SESSION_HOURS`), and only a SHA-256 of the session token is stored.
- The session cookie is HttpOnly and SameSite=Strict, and Secure unless `COOKIE_SECURE=0`. Every form and HTMX
  request carries a CSRF token derived from the session with HMAC.
- Headers: a strict Content-Security-Policy (`script-src 'self'`, `style-src 'self'`, `frame-ancestors 'none'`),
  `X-Frame-Options: DENY`, `nosniff`, `no-referrer`.
- Every action is written to the audit log ("My activity"): sign-in, failed sign-in, alert
  acknowledgement, replay start, Start fresh, retraining request, approval and rejection.

## The served model: the Task 1 Transformer

The console serves the model chosen by the evaluation, the FD001 Transformer (267,265 parameters,
30-cycle window; `configs/mlops/release_transformer.yaml`). The early-warning score is still the
LightGBM classifier from Task 2.

- **How it gets into a release:** Docker startup and every Airflow retraining train it on CPU. They use the fixed
  hyperparameters that Optuna chose in Task 1 run `rul-fd001-sequence-20261207T235307Z-233875`, on the same
  split, window, target cap and early-stopping rule. This takes 2 to 4 minutes. The build reproduces the run:
  validation RMSE 21.81 against 21.78 for that run's seed 42. A config with `run_dir` + `family: transformer`
  + `seed: 42` packages that exact checkpoint instead (RMSE 21.778, built in 6 s).
- **Integrity:** the weights are stored as `rul_model.pt`, SHA-256 checked, and loaded with
  `torch.load(weights_only=True)`, so nothing arbitrary is unpickled.
- **Live and offline give identical numbers:** each window runs as its own forward pass, so the result never
  depends on batch composition. The parity check measured a difference of exactly 0.0 over 50 replayed
  events. One event takes about 40 ms on CPU, faster than the LightGBM baseline's rolling features.
- **Explanations:** Integrated Gradients (captum) on the exact input window stored with each prediction,
  summed per sensor over the 30 cycles. The reference is a healthy engine (mean training reading far from
  failure). Contributions add up to "this engine's prediction minus the healthy reference prediction".
  An error above 5 % is reported as a warning.
- **Images:** the runtime image now includes CPU PyTorch and captum. The Airflow image installs CPU-only
  PyTorch, not the PyPI CUDA build.
- The LightGBM recipe is still in `configs/mlops/release_demo.yaml` for comparison and fast tests.

## Retraining with Airflow

```
Start retraining   ─► API inserts request (queued) ─► Airflow REST API ─► DAG ip_engineer_retraining
   builds a candidate release, runs 7 gates against the live model ─► awaiting_approval (or rejected)
Approve ─► API (promoting) ─► DAG ip_engineer_promotion ─► canary check, atomic switch, rollback on failure
   ─► API and stream worker hot-reload the new release (ReleaseWatcher, no restart)
```

- Airflow 3.0.6 pins SQLAlchemy 1.4, pandas 2.1 and pyarrow 18. The application needs SQLAlchemy 2 and
  pyarrow 23. So the Airflow image installs the application in its own virtualenv (`/opt/ip-venv`), and the
  two DAG tasks run there with `@task.external_python`.
- If an Airflow run dies before our task code runs (lost worker, timeout), the console sees the failed
  run through the Airflow REST API and marks the request failed, so it never waits forever.
- Airflow being down gives a clear 503. Nothing changes, and an approval goes back to "waiting".

**Verified locally on 2026-12-09:** Airflow 3.0.6 standalone, with the console in a real browser (Playwright),
serving the Transformer. Request → Transformer candidate trained in Airflow with gate results took 222 s
(training 207 s on CPU). Approve → new release served took under 1 s. CURRENT switched, and the API
reported the new release without a restart. The DAGs also ran with `dag.test()`. The full Docker Compose stack has since run (see the streaming evaluation); the console sign-in and the
Airflow retraining flow have not been re-tested inside Docker.

## Screens

| Sign-in | Fleet overview |
|---|---|
| ![](../images/console/login.png) | ![](../images/console/overview.png) |

| Retraining waiting for approval | Model page after approval |
|---|---|
| ![](../images/console/retraining-approval.png) | ![](../images/console/model.png) |

![Activity log](../images/console/activity.png)

Screenshots come from a local run on simulated NASA C-MAPSS test engines.

## Limits

- One open retraining request at a time. Roles are `engineer` and `admin` only. There is no password-reset email.
- The older Streamlit dashboard (`dashboard/`) is still there as an internal view. The console replaces it
  for engineers.

Tests: `tests/integration/test_web_console.py`, `tests/integration/test_engineer_ui_api.py` and
`tests/integration/test_sequence_release.py`.
