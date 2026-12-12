# Evaluations

[Back to the main README](../../README.md)

Every number comes from a file under [`results/`](../../results/README.md). Each page says where.

| Question | Short answer | Page |
|---|---|---|
| Which model predicts remaining life best? | Test RMSE 14.9 to 25.1 cycles; XGBoost on FD001/FD003, Transformer on FD002/FD004 | [remaining life](remaining-life.md) |
| Can it warn early without labels? | Moderately (average precision 0.64 to 0.76); pseudo-labels did not help | [anomaly detection](anomaly-detection.md) |
| What does the model look at? | Sensor 11 in every top 5; recent cycles matter most | [explanations](explanations.md) |
| Are foundation models better? | No, and they are far larger | [foundation models](foundation-models.md) |
| Does retraining help? | Under a condition shift, RMSE 51 falls to about 29 | [retraining](retraining.md) |
| Kafka or HTTP, and what survives failures? | Similar capacity, lower delay with Kafka, nothing lost | [streaming and failures](streaming-and-failures.md) |

The official C-MAPSS test files were scored once per frozen run.
