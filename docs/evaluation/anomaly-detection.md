# Early warning: can it raise a flag without many labels?

[Back to the main README](../../README.md) | [All evaluations](README.md)

Label: 1 if the true remaining life is at most 30 cycles (a stand-in, not a recorded fault).

## Results (holdout engines, mean of 3 seeds)

Label definition: y = 1 if true RUL is at most 30 cycles (a proxy, not fault onset). Full table, all label fractions:
`results/anomaly/summary_holdout_by_subset.csv`; per-run files in `results/anomaly/anomaly-fd00*/`.

| Subset | Best novelty detector (average precision) | Pseudo A: revealed only (25%) | Pseudo B | Pseudo C | Pseudo D: oracle |
|---|---|---:|---:|---:|---:|
| FD001 | LSTM autoencoder 0.764 (isolation forest 0.757, best F1 0.808) | 0.972 | 0.971 | 0.973 | 0.988 |
| FD002 | LSTM autoencoder 0.731 | 0.965 | 0.953 | 0.956 | 0.975 |
| FD003 | LSTM autoencoder 0.680 | 0.932 | 0.813 | 0.820 | 0.979 |
| FD004 | isolation forest 0.640 | 0.954 | 0.883 | 0.890 | 0.970 |

![Average precision of the pseudo-label study by subset](../images/charts/anomaly_pseudo_labels.png)

*The vertical axis starts at 0.70, so bar heights exaggerate the gaps; read the printed values.*

- **Unsupervised novelty detectors are weak early-warning detectors here** (average precision 0.64 to 0.76), and worst on the harder subsets.
  Even a few revealed labels (A, 25% of training labels) lift average precision to 0.93 to 0.97.
- **Pseudo-labels did not help and sometimes hurt.** Against A, B and C are equal on FD001, slightly worse on FD002, and clearly worse on
  FD003 and FD004 (average precision down 0.07 to 0.12 at 25%; the paired-bootstrap interval excludes zero in all 3 seeds). The effect shrinks as more labels are revealed (50%).
  So in this prototype the K-Means pseudo-labeller adds noise; the result is negative and reported as such.
- Isolation forest has the lowest false alarms among novelty detectors on FD001 (3.5 per 100 healthy rows), the LSTM autoencoder the highest average precision.
