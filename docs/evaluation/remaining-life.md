# Remaining useful life: how many cycles are left?

[Back to the main README](../../README.md) | [All evaluations](README.md)

Split `split-eb9be29b4747` (by engine, 70/15/15, seed 42). Validation figures are means over seeds 42, 123 and 2026.
RUL is counted in operating cycles.

![Validation error by subset](../images/charts/remaining_life_validation.gif)

![Official test error by subset](../images/charts/remaining_life_test.gif)

![Learning curves on FD001](../images/charts/training_curves_fd001.gif)

## Validation (RMSE in cycles, lower is better)

| Subset | Transformer (window 30) | LSTM (window 30) | Best tabular (XGBoost/LightGBM) | Source |
|---|---:|---:|---:|---|
| FD001 | **22.37** | 23.50 | 24.95 (XGBoost, rolling features, cap 125) | `results/rul/rul-fd001-*` |
| FD002 | **25.79** | 25.97 | 27.68 (XGBoost, regime normalisation) | `results/rul/rul-fd002-fd004-sequence-gpu/`, `rul-fd002-tabular-*` |
| FD003 | **24.14** | 30.09 | 30.55 (XGBoost, global) | same pattern, FD003 |
| FD004 | **31.16** | 33.09 | 33.63 (LightGBM, regime) | same pattern, FD004 |

- **Normalisation matters on multi-condition data.** FD002: per-regime XGBoost RMSE 27.68 vs 32.71 global, NASA score 5.1k vs 12.2k.
  FD004 is mixed: regime gives the lower RMSE (33.6 vs 35.1) but a worse NASA score (215k vs 56k, because it predicts late more often).
- **On validation** the Transformer beats the LSTM on every subset and beats the best tabular model on all four (this did not fully carry over to the official test, see below). Its FD004 validation NASA score is much worse than
  global-normalisation XGBoost (237,561 vs 56,227). RMSE and NASA score disagree there; neither is the full picture.
- FD002 to FD004 sequence models were trained on a Colab T4 (`results/rul/rul-fd002-fd004-sequence-gpu/`, models in `models/`, git-ignored).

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
