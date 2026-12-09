# Model card: IndustrialPulse RUL and anomaly models

- **Intended use:** a research prototype that predicts remaining useful life (cycles) and an early-warning anomaly score for simulated turbofan engines, served through an API, a streaming worker and a dashboard. Not for real maintenance decisions.
- **Models:** tabular XGBoost/LightGBM on rolling-window features (windows 5/10/20/30, mean/std/slope), per-regime or global normalisation; LSTM and Transformer encoder over 30-cycle windows; anomaly classifier trained on a proxy label (RUL at most 30). Release bundles pair a RUL model, an anomaly model, thresholds and an alert policy, with checksums.
- **Training data:** C-MAPSS training engines only (see `data-card.md`). Seeds 42, 123, 2026.
- **Performance:** see `results.md`. Validation RMSE 22 to 31 cycles depending on subset (Transformer). Official test RMSE (terminal endpoints): 14.9 to 25.1 depending on subset and best model (`results.md`).
- **Known weaknesses:** (1) accuracy drops sharply on a new operating-condition domain unless the model is retrained (RMSE 51 vs 29 on FD002 engines, `retraining-results.md`); (2) FD004 NASA score is worse with regime normalisation even though RMSE is better; (3) the anomaly label is a proxy for degradation, not a recorded fault; (4) single-event inference takes about 50 to 120 ms on CPU (feature computation dominates).
- **Serving safeguards:** a release must pass an online/offline parity check (1e-5), accuracy, latency and size gates before promotion; rollbacks are recorded.
- **Limits:** 3 seeds; simulated data; no CI run yet.
