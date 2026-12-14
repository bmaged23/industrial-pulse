# STATUS

Live record of milestones, real evidence, blockers and changed assumptions.
Simulated-data research prototype; RUL is in operating cycles. Last updated 2026-12-13.

## Milestones

| Milestone | Status | Evidence | Notes |
|---|---|---|---|
| M0 Foundation | built; Docker verified 2026-12-10 (both images build, full stack starts healthy) | `uv run pytest -q -m "not real_data"` (185 passed, 1 skipped on GitHub 2026-12-14 with PyTorch 2.10; the skip is the Airflow DAG test, covered by the release pipeline loading every DAG in the built image), ruff, mypy on typed core; workflows `ci.yml`, `security.yml`, `release.yml`, `benchmark.yml` | CI runs on GitHub on every push. It failed until 2026-12-09 (one unformatted file; pip-audit on pyarrow 21, pytest 8.4); fixed by formatting and upgrading to pyarrow 23.0.1 / pytest 9. Images rebuilt from scratch and the full stack run on Docker 2026-12-11 |
| M1 Data foundation | done | `data/manifests/prepare_*.json`, `split_*_seed42.json` | Four subsets parsed and validated |
| M2 Task 1A tabular | FD001-FD004 validation done | `results/rul/rul-fd00{1,2,3,4}-tabular-*` | Frozen and scored once on the official test 2026-12-09 (`results/rul/FROZEN_FOR_TEST.json`, `test_summary_frozen.csv`) |
| M3 Task 1B sequence | validation done for FD001-FD004 (Transformer beats LSTM on every subset; FD002 25.8, FD003 24.1, FD004 31.2 RMSE, vs XGBoost 27.7 / 30.6 / 33.6) | `results/rul/rul-fd001-sequence-*`, `results/rul/rul-fd002-fd004-sequence-gpu/` | FD002-FD004 trained on Colab T4, now local in `results/rul/rul-fd00{2,3,4}-sequence-*`. Official test (2026-12-09): Transformer best on FD002 (25.09) and FD004 (24.80); XGBoost best on FD001 (14.93) and FD003 (16.96); LSTM beats Transformer on FD003 (17.4 vs 19.4). Validation ranking only partly carried over (`docs/evaluation/README.md`). Foundation-model check 2026-12-09 (Timestral 209M, Chronos-2, TimesFM 3.0; frozen, LoRA, full; FD001/FD002 validation): none beat the Transformer (best Chronos-2 full 23.37 / 27.53 vs 22.37 / 25.79); Transformer kept, not scored on test (`docs/evaluation/foundation-models.md`) |
| M4/M5 Task 2 | FD001-FD004 done (2026-12-09) | `results/anomaly/anomaly-fd00*`, `docs/evaluation/README.md`, `docs/images/charts/anomaly_pseudo_labels.png` | Pseudo-labels did not help (hurt on FD003/FD004); `metrics.csv` also holds `official_test_terminal` rows; nothing was chosen from them |
| M6 Task 3 XAI | done on real FD001 (2026-12-10) | `results/explanations/xai-fd001-20261210T014059Z-0c4195/`, `docs/evaluation/explanations.md` | Tabular (TreeSHAP, permutation, PDP/ICE, LIME), anomaly, autoencoder and served-Transformer (IG + occlusion) explanations; sensor 11 is in every model's top 5. Sensor selection keeps all 15 (top-k no better than random; >2 % RMSE loss). Test used once for the locked subset (RMSE 14.8-15.3). The Dec 8 run was incomplete |
| M7/M8 Task 4 | run on the Docker stack; full rerun on the indexed database 2026-12-12 | `docs/evaluation/streaming-and-failures.md`, `docs/images/charts/streaming_load_test.png`, `tests/load/run_load_test.sh`, `tests/load/stream_bench.py`, `tests/failure/run_failure_tests.sh`, `tests/load/summarize_results.py`, `results/streaming/` | Full stack runs in Docker (bootstrap trains the Transformer in ~4 min; all services healthy). On the indexed database: Kafka 18.6 / 27.9 / 45.9 events/s with 1 / 2 / 4 workers, HTTP 35.0; median 55 vs 328 ms at 15 events/s; five failure scenarios with 0 lost and 0 stored twice. The benchmark found four serving problems, all fixed (threads, lock contention, LightGBM warning, missing `predictions.event_id` index). Each configuration was run once; repeated 2-worker capacity differs by up to 30 %. Monitoring checked 2026-12-12: Prometheus reads the API and both workers and all six Grafana panels show data (`docs/images/monitoring/grafana_dashboard.png`); four setup bugs fixed first (metrics token, per-process counters, only one worker scraped, Kafka-path predictions not counted). |
| M9/M10 Task 5 | code, Airflow DAGs (verified against Airflow 3.0.6 DagBag in a throwaway venv), tests | `configs/mlops/policies.yaml`, `tests/integration/test_retraining*.py` | A/B/C experiment run on real data 2026-12-09 (`docs/evaluation/retraining.md`; a parity bug found and fixed first); DVC initialised 2026-12-09 (`data/raw.dvc`, `data/processed.dvc`, local cache only, no remote) |
| M11 Release | published; first pipeline release v0.2.6 on 2026-12-14, newest v0.2.7 the same day | github.com/bmaged23/industrial-pulse (public); Docker Hub `bmaged23/industrial-pulse` and `bmaged23/industrial-pulse-airflow`, tags `0.1.0` to `0.2.7` and `latest`; GitHub releases v0.2.6 and v0.2.7 with both SBOMs | Documentation reorganised 2026-12-12: README, evaluation pages, guides, model and data cards, console tour (GIF, video, `docs/guides/how-to-use.md`). MIT LICENSE added with approval. Versions up to 0.2.5 were pushed by hand (a thin code layer over local images). From 0.2.6, `release.yml` builds both images from source, smoke-tests them, checks their model libraries against `uv.lock`, scans them with Trivy and publishes them with SBOMs. Its first dry run blocked PyTorch 2.8 (CVE-2026-24747) and 9 Debian packages; building it found numpy 1.26 in the old Airflow image against 2.2 in the app. From 0.2.7, the release check also runs the three scheduled retraining DAGs end to end in Airflow; doing so found four faults that stopped them (they ran in Airflow's own Python, used parameter names Airflow reserves, stored each key of a result as its own XCom, which Airflow 3.0 cannot do for an empty value, and LightGBM lacked its OpenMP library in both images), all fixed |
| M12 Engineer UI | built and tested locally (2026-12-09); run in Docker 2026-12-12 | `src/industrial_pulse/web/`, `tests/integration/test_web_console.py`, `test_engineer_ui_api.py`, `test_sequence_release.py`, `docs/guides/engineer-console.md` | FastAPI + Jinja2 + HTMX console: sign-in (scrypt, lockout, sessions), engines scoped per engineer, CSRF, strict CSP, audit log; all five tasks. Serves the Task 1 FD001 Transformer (`configs/mlops/release_transformer.yaml`, fixed tuned params, val RMSE 21.81 vs 21.78 in the research run; live/offline parity diff 0.0; ~40 ms/event; Integrated Gradients explanations). Retraining runs through Airflow DAGs `ip_engineer_retraining` / `ip_engineer_promotion` (app in its own venv inside the Airflow image: Airflow 3.0.6 pins SQLAlchemy 1.4). Verified end to end against a local Airflow 3.0.6 standalone in a real browser (Transformer request→gates 222 s, approve→live <1 s, hot-reload). Compose stack runs in Docker (2026-12-11: bootstrap builds the Transformer, services healthy); console login, replay, alerts, explanation, retraining request, approval and hot-reload were run inside Docker on 2026-12-12 while recording the tour (`scripts/reports/record_console_tour.py`). That run also found that the API could not write its metrics after a container restart; fixed (tmpfs `mode=1777`) |

## Data facts verified on the real archive

- Archive: `CMAPSSData.zip`, MD5 `79a22f36e80606c69d0e9e4da5bb2b7a` (matches the published value),
  SHA-256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`, 12,425,978 bytes,
  from the NASA PCoE Zenodo record 15346912. Raw files are git-ignored.
- **Changed assumption:** FD004 contains **249 train / 248 test** engines (RUL_FD004.txt has 248
  rows). The archive readme and the spec list 248 / 249. The parser asserts the actual counts.
- No cycle gaps, duplicates or non-finite values in any subset.
- Near-constant sensors on train: FD001 `sensor_01, 05, 10, 16, 18, 19`; FD003 `sensor_01, 05, 16,
  18, 19`; none in FD002/FD004 (six operating conditions).
- Split `split-eb9be29b4747` (seed 42, 70/15/15 by engine, stratified by subset):
  496 train / 106 validation / 107 holdout engines. Official TEST is locked.

## Decisions

- Python 3.12 (uv-managed), CPU PyTorch 2.10 wheel from the PyTorch CPU index; CUDA optional.
- Validation endpoints: 5 seeded truncation cutoffs per complete validation engine (true RUL ≤ 200)
  to mirror the truncated official test; validation metrics use raw labels.
- Tree-model early stopping (XGBoost/LightGBM) uses the validation engines, the same set used for
  Optuna selection. Official test is only scored by an explicit `evaluate rul --split test`.
- Final models are fit on the training split only (no train+validation refit); holdout engines are
  reserved for development checks.
- Compute: laptop for small tests only; Kaggle CPU and GPU (second account) for long runs, with
  timestamped logs and a resource monitor in every notebook (user, 2026-12-08/09).

## Changed assumptions (with reasons)

- **Task 5 normalisation (2026-12-08):** policy releases use per-regime normalisation (k=6),
  chosen from Task 1 validation: FD002 RMSE 27.7 vs 32.7 (XGBoost), NASA 5.1k vs 12.2k. FD004 is
  mixed (RMSE 33.6 vs 35.1 for regime, NASA 215k vs 56k for global). Not chosen from policy outcomes.
- **Latency gate is relative:** candidate median latency <= 1.5x champion measured back to back,
  plus a 1000 ms p95 ceiling. An absolute 100 ms gate failed spuriously under CPU contention.
  Single-event `predict_history` costs ~50-120 ms here (pandas feature transform ~53 ms); an
  optimised inference path may be needed for the streaming SLO.
- **Airflow:** a DAG file is only discovered when its text contains both "airflow" and "dag"; the
  repo-level `airflow/` folder shadows the real package as a namespace package, so the DagBag test
  probes `airflow.models`.

- **Task 2 pseudo-labeller selection criterion (2026-12-08):** the first development smoke run
  (FD001, seed 42) selected k and the margin by validation *accuracy* of accepted pseudo-labels.
  That picked k=2 for every label fraction, where the near-failure cluster stays unmapped, so all
  accepted pseudo-labels were healthy (positive rate 0.0, accuracy 1.0). Switched to validation
  **macro-F1 over both classes with abstentions counted as misses** (`pseudo.selection_metric`),
  coverage floor 0.1. Decided from the validation audit before the final run; holdout/test scores
  were not used for the choice. Smoke output kept in `logs/smoke_anomaly/` (git-ignored).
- **Streaming history length:** predictions report the true number of cycles seen per engine
  (`engines.n_readings`), not the length of the bounded feature buffer.

## Blockers / pending user decisions

- LICENSE: MIT added 2026-12-09 (approved by the user).
- Google Drive connector (to read the Kaggle API key) failed to connect; not needed so far.
- Git: repo github.com/bmaged23/industrial-pulse, private until 2026-12-12, then made public (approved), after a scan of the whole history for keys, private addresses and personal paths.
- Docker Hub: both images and their overview pages published 2026-12-12/13 (approved).
- Open: numbered release and a clean image rebuild for the next version; the script that drew `docs/images/charts/anomaly_pseudo_labels.png` is not in the repository.
- Security audit: PYSEC-2026-2447 in diskcache 5.6.3 (via DVC, optional mlops extra) has no fixed
  release; ignored in `security.yml` as an accepted risk until a fix ships.
- Security audit, 2026-12-12: PYSEC-2026-4403 to 4406 in orjson 3.13.0 (via DVC, optional mlops
  extra; 3.13.0 is the latest release and lists no fix); ignored in `security.yml` as an accepted
  risk (approved by the user). Remove the ignores when a fixed orjson ships.
- Docker: M0 image/Compose and M7/M8 ran 2026-12-11/12. WSL is limited to 5 GB since 2026-12-12: Windows ran out of virtual memory because the page file configured on D: is not being created (only 1 GB on C: is active). After the restart of 2026-12-12 the page file on C: was 2 GB and the one on D: was still not active; memory ran full during an Airflow retraining.
