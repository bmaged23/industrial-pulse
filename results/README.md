# Results

[Back to the main README](../README.md)

Output of every experiment, kept as produced. Model files and large tables are not in git.

| Folder | Contents | Explained in |
|---|---|---|
| `rul/` | remaining-life training runs (`rul-<subset>-tabular-…`, `rul-<subset>-sequence-…`), frozen test record and summary | [remaining life](../docs/evaluation/remaining-life.md) |
| `anomaly/` | early-warning and pseudo-label runs | [anomaly detection](../docs/evaluation/anomaly-detection.md) |
| `explanations/` | explanation runs; the current one ends in `0c4195` | [explanations](../docs/evaluation/explanations.md) |
| `foundation-models/` | foundation model runs and logs | [foundation models](../docs/evaluation/foundation-models.md) |
| `retraining/` | retraining policy runs; `superseded-…` is an invalid run kept for the record | [retraining](../docs/evaluation/retraining.md) |
| `streaming/load-test-final/` | the load test the documentation reports | [streaming](../docs/evaluation/streaming-and-failures.md) |
| `streaming/failure-test-final/` | the failure tests the documentation reports | [streaming](../docs/evaluation/streaming-and-failures.md) |
| `streaming/earlier-runs/` | earlier and discarded runs, with notes | [streaming](../docs/evaluation/streaming-and-failures.md) |
