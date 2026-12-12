# Evidence table

Every number below comes from a file under `results/` (listed in the last column). Validation numbers
are means over seeds 42, 123, 2026 unless stated. RUL is in operating cycles. All runs use split
`split-eb9be29b4747` (engine-level, 70/15/15, seed 42). The official C-MAPSS test files were scored once per frozen run (see the test section below).

## Task 1: remaining useful life (validation RMSE, lower is better)

| Subset | Transformer (window 30) | LSTM (window 30) | Best tabular (XGBoost/LightGBM) | Source |
|---|---:|---:|---:|---|
| FD001 | **22.37** | 23.50 | 24.95 (XGBoost, rolling features, cap 125) | `results/rul/rul-fd001-*` |
| FD002 | **25.79** | 25.97 | 27.68 (XGBoost, regime normalisation) | `results/rul/colab-sequence-gpu/`, `rul-fd002-tabular-*` |
| FD003 | **24.14** | 30.09 | 30.55 (XGBoost, global) | same pattern, FD003 |
| FD004 | **31.16** | 33.09 | 33.63 (LightGBM, regime) | same pattern, FD004 |

- **Normalisation matters on multi-condition data.** FD002: per-regime XGBoost RMSE 27.68 vs 32.71 global, NASA score 5.1k vs 12.2k.
  FD004 is mixed: regime gives the lower RMSE (33.6 vs 35.1) but a worse NASA score (215k vs 56k, because it predicts late more often).
- **On validation** the Transformer beats the LSTM on every subset and beats the best tabular model on all four (this did not fully carry over to the official test, see below). Its FD004 validation NASA score is much worse than
  global-normalisation XGBoost (237,561 vs 56,227). RMSE and NASA score disagree there; neither is the full picture.
- FD002 to FD004 sequence models were trained on a Colab T4 (`results/rul/colab-sequence-gpu/`, models in `models/`, git-ignored).

### Official test (terminal endpoints), frozen models, scored once

Freeze record with file hashes, written before any test row was read: `results/rul/FROZEN_FOR_TEST.json`. Models were chosen on validation only.
Sequence rows are the mean over seeds 42/123/2026 (sd of RMSE in brackets); tabular rows are the validation-best variant, single seed 42.
Source: `metrics_test.csv` in each run folder; summary `results/rul/test_summary_frozen.csv`.

| Subset (test engines) | Transformer RMSE | LSTM RMSE | Tabular RMSE | Best on test | NASA score per engine (Transformer / LSTM / tabular) |
|---|---:|---:|---:|---|---|
| FD001 (100) | 16.99 (0.77) | 16.85 (1.00) | **14.93** (XGBoost) | tabular | 7.7 / 8.0 / 3.6 |
| FD002 (259) | **25.09** (0.15) | 25.88 (0.31) | 26.39 (XGBoost, regime) | Transformer | 24.7 / 24.3 / 29.8 |
| FD003 (100) | 19.35 (0.28) | 17.38 (0.35) | **16.96** (XGBoost) | tabular | 20.4 / 9.5 / 6.6 |
| FD004 (248) | **24.80** (0.35) | 25.98 (0.05) | 26.73 (LightGBM, regime) | Transformer | 23.0 / 17.6 / 19.1 |

- **The validation ranking only partly held on the official test.** The Transformer is best on the two multi-condition subsets (FD002, FD004), by 1.3 to 1.9 RMSE
  over the best tabular model. On the single-condition subsets (FD001, FD003) XGBoost is best, and on FD003 the LSTM also beats the Transformer, the reverse of validation.
- Test RMSE is lower than validation RMSE for every model (for example FD001 XGBoost 14.9 vs 25.0): validation scores 5 random truncation points per engine, which includes early-life endpoints, while the test scores one terminal point per engine.
  The two numbers are not comparable in size, only in ranking.
- The Transformer's NASA score is worse than the LSTM's on FD003 and FD004, so it is not uniformly best when late predictions are penalised.
- With only 3 seeds and 100 to 259 engines per subset, differences below about 1 RMSE should not be treated as real.

## Task 2: anomaly detection and pseudo-labels (holdout engines, mean of 3 seeds)

Label definition: y = 1 if true RUL is at most 30 cycles (a proxy, not fault onset). Full table, all label fractions:
`results/anomaly/summary_holdout_by_subset.csv`; per-run files in `results/anomaly/anomaly-fd00*/`.

| Subset | Best novelty detector (average precision) | Pseudo A: revealed only (25%) | Pseudo B | Pseudo C | Pseudo D: oracle |
|---|---|---:|---:|---:|---:|
| FD001 | LSTM autoencoder 0.764 (isolation forest 0.757, best F1 0.808) | 0.972 | 0.971 | 0.973 | 0.988 |
| FD002 | LSTM autoencoder 0.731 | 0.965 | 0.953 | 0.956 | 0.975 |
| FD003 | LSTM autoencoder 0.680 | 0.932 | 0.813 | 0.820 | 0.979 |
| FD004 | isolation forest 0.640 | 0.954 | 0.883 | 0.890 | 0.970 |

![Average precision of the pseudo-label study by subset](images/anomaly_pseudo_labels.png)

*The vertical axis starts at 0.70, so bar heights exaggerate the gaps; read the printed values.*

- **Unsupervised novelty detectors are weak early-warning detectors here** (average precision 0.64 to 0.76), and worst on the harder subsets.
  Even a few revealed labels (A, 25% of training labels) lift average precision to 0.93 to 0.97.
- **Pseudo-labels did not help and sometimes hurt.** Against A, B and C are equal on FD001, slightly worse on FD002, and clearly worse on
  FD003 and FD004 (average precision down 0.07 to 0.12 at 25%; the paired-bootstrap interval excludes zero in all 3 seeds). The effect shrinks as more labels are revealed (50%).
  So in this prototype the K-Means pseudo-labeller adds noise; the result is negative and reported as such.
- Isolation forest has the lowest false alarms among novelty detectors on FD001 (3.5 per 100 healthy rows), the LSTM autoencoder the highest average precision.

## Task 3: explanations (FD001)

Full run on the real FD001 models, 2026-12-10, in `results/xai/xai-fd001-20261210T014059Z-0c4195/`. Details are in [`explanations.md`](explanations.md).
- **Methods:** TreeSHAP, permutation, PDP/ICE, LIME and autoencoder error for the tabular and anomaly models; Integrated Gradients and occlusion for the served Transformer.
- **Sensors:** sensor 11 is in every model's top 5, and sensor 15 in all but the autoencoder's.
- **Recent cycles count most:** the last 5 cycles move the Transformer's prediction most (49 cycles when hidden).
- **No sensors dropped:** removing any sensors cost more than 2 % RMSE, and importance-ranked subsets did no better than random ones. The earlier run `xai-fd001-20261208T010601Z-66735a` was incomplete and is superseded.

## Task 5: retraining policies (real C-MAPSS streams)

See `docs/retraining-results.md`. Under drift, retraining cuts RMSE on new engines from 51.1 to 28.6-28.9 (A to B/C); periodic and
drift-triggered retraining are equivalent in accuracy, and drift-triggered costs 2.6 times more training time on the shifted stream.
Source: `results/retraining/retraining-policies-20261209T001122Z-eabc8f/`.

## Task 4: Kafka vs synchronous HTTP, failure scenarios (Docker stack)

See `docs/streaming-benchmark.md` (tables generated by `benchmarks/summarize_task4.py`) and `docs/images/streaming_benchmark.png`.
Sources: `results/benchmark/task4-20261211T233201Z/` (final full pass), `task4-20261211T203842Z/` (first full pass),
`task4-20261212T000928Z-after-index-fix/`, `failures-20261211T231523Z/`.

| Measure | Result |
|---|---|
| Capacity at equal compute (2 workers vs 2 API processes) | 32.2 vs 33.9 events/s (first pass), 26.0 vs 26.0 (final pass); 36.3 vs 32.4 after the index fix |
| Kafka scale-out, 1 / 2 / 4 workers | 17.5 / 32.2 / 45.7 events/s (first pass), 15.1 / 26.0 / 26.7 (final pass, database-limited) |
| Steady 15 events/s, median latency, Kafka vs HTTP | 100 vs 487 ms (first pass), 66 vs 572 ms (final pass) |
| Overload, 60 events/s for 60 s | Kafka accepts all 3,600 and catches up 88 to 152 s later; HTTP accepts 1,360 / 1,163 |
| Failure scenarios (worker kill, broker kill, database down, poison messages, redelivery) | 0 lost, 0 stored twice, 0 gaps in all five |
| Missing `predictions.event_id` index (found by the benchmark) | 19.1 events/s without it, 28.2 to 29.5 with it, on 168,000 rows |

Capacity numbers in the two full passes predate the index fix; a full pass after it is still to do, as is checking the
Prometheus/Grafana profile.
