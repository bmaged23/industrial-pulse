# Scripts

[Back to the main README](../README.md)

| File | What it does |
|---|---|
| `training/train_other_subsets.sh` | trains the FD002 to FD004 tabular models |
| `training/train_sequence_models_gpu.ipynb` | trains the FD002 and FD004 sequence models on a free Colab GPU |
| `training/foundation_models_frozen.py` | evaluates frozen foundation models |
| `training/foundation_models_finetune.py` | fine-tunes foundation models (LoRA and full) |
| `training/kaggle_runner.py` | adds stage logs and a resource monitor to Kaggle notebooks |
| `reports/make_report_charts.py` | draws the documentation charts from result files |
| `reports/draw_engine_diagram.py` | draws the engine diagram |
| `reports/draw_banner.py` | draws the README banner |

The main training commands are part of the application: `uv run industrial-pulse --help`.
