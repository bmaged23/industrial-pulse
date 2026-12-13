# What the models look at (FD001)

[Back to the main README](../../README.md) | [All evaluations](README.md)

![Sensor importance of the tabular model](../images/charts/explain_sensor_importance.gif)

![Which sensors and cycles move the Transformer](../images/charts/explain_transformer_heatmap.gif)


All numbers come from one run on the real FD001 models, `results/explanations/xai-fd001-20261210T014059Z-0c4195/`. It took 165 s on CPU and was run on
2026-12-10 with `configs/xai/default.yaml`. The models explained are:
- the Task 1 LightGBM model on rolling features, run `rul-fd001-tabular-20261207T230135Z-97cc78`;
- the Task 1 **Transformer**, the served model (run `rul-fd001-sequence-20261207T235307Z-233875`, seed 42);
- the early-warning classifier.

Everything was computed on validation engines and training backgrounds. The official test was used once
only, to score the locked sensor subset. These results describe what the models use. They do not identify
a physical cause.

## Which sensors matter

| Model | Method | Top sensors (most important first) |
|---|---|---|
| Tabular RUL (LightGBM) | TreeSHAP, 600 rows | 4, 9, 11, 15, 14 |
| Tabular RUL (LightGBM) | Permutation | 4, 9, 15, 11, 12 |
| **Transformer RUL (served)** | Integrated Gradients, 75 windows | **11, 12, 13, 7, 15** |
| Early-warning classifier | TreeSHAP (log-odds) | 11, 15, 4, 21, 12 |
| Early-warning classifier | Permutation | 11, 15, 2, 4, 14 |
| Autoencoder (unsupervised) | Per-sensor reconstruction error | 14, 9, 11, 13, 7 |

Sensors **11 and 15 appear in every top-5 list except the autoencoder's**, and sensor 11 is in all of them.
The tree model leans on sensors 4 and 9, while the Transformer leans on 12 and 13 more. Both models reach a
similar error, but through partly different sensors.

## How far to trust the explanations

- **TreeSHAP adds up.** For the tree models the contributions sum to the prediction, with a largest error of
  0.49 cycles for RUL and 0.63 log-odds for the anomaly model.
- **Integrated Gradients converges** on the Transformer: the mean gap is 0.012 cycles (0.072 at most) against a
  healthy-engine reference window.
  - The sensor ranking barely depends on that reference. Rank correlation with a zero baseline is 0.96.
  - It agrees only moderately with sensor-by-sensor occlusion (rank correlation 0.61). Read the exact order
    beyond the top 2 or 3 sensors with care.
- **Occlusion confirms it on time.** Integrated Gradients and occlusion agree on *which cycles* matter: rank
  correlation 0.94 with 5-cycle blocks and 1.0 with 10-cycle blocks.
  - **The last 5 cycles matter most.** Hiding them changes the prediction by 49 cycles on average, against
    6 to 28 cycles for older blocks.
  - Hiding the block that Integrated Gradients ranks first changes the prediction by 52.7 cycles, against 20.8
    for a random block. So the method finds the parts of the input the model really uses.
- **LIME is weak here.** Its local surrogate explains only R² = 0.57 of the model around a point, though the top-5
  features are stable across 5 seeds (Jaccard 0.8). We use it as a cross-check, not as the explanation.
- **Partial dependence:** across its range, the 10-cycle mean of sensor 4 moves the tree model's prediction by
  about 11 cycles.

## Can we drop sensors? No

Rule, set before looking at the results: keep the smallest top-k set whose mean validation RMSE is within 2 % of
using all 15 sensors. Three seeds; the tabular model is retrained for each subset.

| Sensors used | Validation RMSE (mean ± sd) | NASA score |
|---|---|---|
| All 15 | **25.39 ± 0.28** | 1334 |
| Top 10 by importance | 26.11 ± 0.75 | 1560 |
| Random 10 (3 draws) | 25.59 to 25.85 | 1472 to 1957 |
| Top 5 by importance | 27.17 ± 0.07 | 1954 |
| Random 5 (3 draws) | 27.06 to 28.15 | 1918 to 2690 |

Result: **all 15 sensors are kept.**
- Every smaller set loses more than 2 %.
- Picking sensors by importance was **no better than picking them at random** at 10 sensors. With 5 sensors it
  only beat 2 of the 3 random draws.
- The likely reason is that the sensors are highly redundant: several of them track the same degradation.
- Scored once on the official FD001 test, the locked all-sensor model gets RMSE 14.8 to 15.3 across the three
  seeds.

This answers the Task 3 question honestly. Importance rankings are useful for explaining a prediction, but on
FD001 they do not justify removing sensors.

The console's "Why?" panel uses the same Integrated Gradients method on each live prediction
(`engineer-console.md`).
