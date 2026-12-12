# Foundation models vs. our LSTM/Transformer

[Back to the main README](../../README.md) | [All evaluations](README.md)

![Foundation models on FD001](../images/charts/foundation_models_fd001.png)

![Foundation models on FD002](../images/charts/foundation_models_fd002.png)


Before settling on the small from-scratch models we checked whether pretrained time-series foundation models do better. Timestral 209M, Chronos-2 and TimesFM 3.0 read the same 30-cycle sensor windows (one embedding per sensor) and a head predicts RUL. Each was tried frozen (ridge head, Kaggle CPU), with LoRA, and fully fine-tuned (MLP head, Kaggle T4). Same split, features, normalisation, RUL cap (125) and validation endpoints as the LSTM/Transformer. Validation only: the official test set was not used, because no foundation model won on validation.

Validation RMSE (lower is better; MAE in brackets where measured):

| Model | Parameters | FD001 | FD002 |
|---|---|---|---|
| **Transformer (ours, from scratch)** | ~267k (FD001) / ~26k (FD002) | **22.37** (16.5) | **25.79** |
| LSTM (ours, from scratch) | ~74k / ~7k | 23.50 (16.5) | 25.97 |
| Chronos-2, full fine-tune | ~119M | 23.37 (17.6) | 27.53 (20.9) |
| Chronos-2, LoRA (r=4) | ~119M (1.0M trained) | 24.75 (21.3) | 30.04 (21.6) |
| TimesFM 3.0, full fine-tune | ~331M | 25.36 (19.1) | 31.99 (23.6) |
| Timestral 209M, LoRA (r=4) | ~209M (1.5M trained) | 25.98 (18.9) | 28.82 (23.3) |
| Timestral 209M, full fine-tune | ~209M | 27.03 (20.7) | 28.12 (21.7) |
| Timestral 209M, frozen + ridge | ~209M | 26.96 (19.0) | 29.62 (21.9) |
| Chronos-2, frozen + ridge | ~119M | 27.05 (18.8) | 30.22 (22.9) |
| TimesFM 3.0, frozen + ridge | ~331M | 27.66 (20.0) | 30.59 (22.5) |
| TimesFM 3.0, LoRA (r=4) | ~331M (2.1M trained) | 28.63 (21.8) | 30.71 (22.1) |
| Raw-window ridge (no model) | — | 30.08 (22.1) | 32.20 (23.9) |

**Decision: keep the Transformer.** It is the most accurate on both subsets and roughly 360 to 7,700 times smaller than the foundation models, so it is also far cheaper to serve. The best foundation model, fully fine-tuned Chronos-2, ties the LSTM on FD001 but stays about 1 to 1.7 RMSE behind the Transformer.

The comparison is not equal-budget. The Transformer and LSTM were tuned (8 Optuna trials), trained on all training windows for up to 40 epochs and averaged over 3 seeds. The foundation models used 2,000 strided training windows, at most 4 epochs, default settings and one seed. Their epoch-to-epoch scores were noisy, so differences of 1 to 2 RMSE are uncertain. 
## How it was run

- **Frozen** (`scripts/training/foundation_models_frozen.py`, Kaggle CPU, about 20 minutes per model): the backbone embeds every training and validation window once; a ridge head (alpha chosen on validation) predicts RUL.
- **LoRA and full fine-tuning** (`scripts/training/foundation_models_finetune.py`, one Kaggle T4 job, about 47 minutes for all 12 runs): the backbone gives one embedding per sensor channel, the channels are concatenated, and an MLP head predicts RUL/125 with a Huber loss. LoRA rank 4 on every linear layer (learning rate 1e-4), full fine-tuning at 1e-5, head at 1e-3, batch 16, early stop after 2 epochs without improvement, best epoch kept.
- Normalisation as for the LSTM/Transformer: global on FD001, per-regime (6 regimes) on FD002.
- Model checkpoints: `amazon/chronos-2`, `mistralai/Timestral-209M`, `google/timesfm-3.0-pytorch` from Hugging Face. No fine-tuned weights were kept, because none of them was selected.

## Files

| What | Where |
|---|---|
| Frozen runs: results and Kaggle logs | `results/foundation-models/frozen_validation_cpu_*.jsonl`, `frozen_cpu_*.log` |
| LoRA/full runs: results (with per-epoch history) and Kaggle log | `results/foundation-models/finetune_validation_gpu.jsonl`, `finetune_gpu_kaggle.log` |
| LSTM/Transformer baselines | `results/rul/rul-fd00{1,2}-sequence-*/metrics_validation_summary.csv` |

## Possible follow-up (not run)

An equal-budget run of fully fine-tuned Chronos-2 (all training windows, up to 40 epochs, 3 seeds) would show whether the gap closes. Even then the size and serving cost favour the Transformer.
