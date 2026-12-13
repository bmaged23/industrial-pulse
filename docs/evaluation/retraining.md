# Retraining: does it help when conditions change?

[Back to the main README](../../README.md) | [All evaluations](README.md)

![Error on new engines over time](../images/charts/retraining_error_over_time.gif)

![Training cost per policy](../images/charts/retraining_cost.gif)


Run `retraining-policies-20261209T001122Z-eabc8f` (Kaggle CPU, 20 min, 3 seeds). Raw outputs are in
`results/retraining/retraining-policies-20261209T001122Z-eabc8f/`; the run log is `kaggle_run.log` there.

**Policies:** A = static (never retrain), B = periodic (every 5 batches, if eligible), C = drift-triggered.
**Streams:** `shifted` = FD001 engines, then FD002 engines (operating-condition shift); `control` = FD002 only (no drift).
Thresholds were frozen on a separate development stream (FD003 to FD004) before any policy ran. All candidates pass the same release gates.
The official C-MAPSS test files were not used.

## Results (mean over seeds 42, 123, 2026; RMSE in cycles, lower is better)

| Stream | Policy | RMSE on new engines | NASA score / engine | RMSE on old engines | Candidates | Promoted | Rejected | Train wall time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| shifted | A static | 51.08 | 451.5 | 27.17 | 0 | 0 | 0 | 0 |
| shifted | B periodic | 28.90 | 32.2 | 25.89 | 2.0 | 1.67 | 0.33 | 60.7 |
| shifted | C drift | **28.59** | 32.5 | 26.30 | 5.3 | 3.0 | 2.33 | 159.9 |
| control | A static | 30.75 | 50.1 | 30.75 | 0 | 0 | 0 | 0 |
| control | B periodic | **28.84** | 35.1 | 28.84 | 2.0 | 1.33 | 0.67 | 58.8 |
| control | C drift | 30.75 | 50.1 | 30.75 | 0 | 0 | 0 | 0 |

Drift detection on the shifted stream: first trigger 0.67 batches after onset (mean), 0.33 false-trigger batches per run.

## What it shows

- **Under drift, retraining matters a lot.** A to B and A to C cut RMSE on the new engines by 41 to 45% (paired bootstrap CIs exclude zero in all 3 seeds). The static model's NASA score is about 14 times worse.
- **B and C are equivalent in accuracy** (differences within noise: CIs include zero in 3 of 3 seeds, or the policies were identical). **C costs 2.6 times more training time** than B (160 s vs 61 s) because it retrains and gets rejected more often (7 of 16 candidates rejected, versus 1 of 6 for B).
- **With no drift, C correctly does nothing**, as designed. B still helps on the control stream (RMSE 30.75 to 28.84), because the initial champion was trained on only 50 engines, so more data helps. That gain is data, not drift adaptation, and B pays for it with extra training.
- Caveats: 3 seeds, one stream pair (FD001 to FD002), one fixed periodic interval, simulated label delay. These are research-prototype results, not production evidence.

## A bug this run found and fixed

The first full run (kept as `superseded-prefix-run-...`) was invalid: every retrained candidate failed the online/offline parity gate (mismatch up to 0.3 RUL against a 1e-5 limit), so no policy ever promoted anything. The cause was float noise (about 1e-14) in the rolling slope, which depends on how much history precedes the window and flips tree splits at exactly 0 for flat sensors. Fixed by rounding rolling features to 12 decimals in `features/pipeline.py`, with a regression test (`test_online_offline_features_are_bit_identical_on_flat_stretches`).
