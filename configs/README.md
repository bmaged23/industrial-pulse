# Training and release settings

[Back to the main README](../README.md)

| File | What it sets |
|---|---|
| `data/fd001.yaml`, `data/all.yaml` | which subsets are prepared |
| `rul/baselines.yaml`, `rul/tabular_fd00*.yaml` | gradient boosting models |
| `rul/sequence_fd00*.yaml`, `rul/subset_base.yaml` | LSTM and Transformer models |
| `anomaly/pseudo.yaml` | early-warning and pseudo-label study |
| `xai/default.yaml` | explanation run |
| `mlops/release_transformer.yaml` | the served model release and its checks |
| `mlops/release_demo.yaml` | lighter release for fast tests |
| `mlops/policies.yaml` | retraining policy experiment |
