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
| `reports/draw_flow_diagram.py` | draws the animated how-it-works diagram |
| `reports/draw_hub_images.py` | draws the pictures for the Docker Hub pages |
| `reports/record_console_tour.py` | takes the step pictures and writes the how-to-use guide, from a running system |
| `reports/record_console_video.py` | records the product demo on the real console: sharp 1080p video with title and results cards, captions, and a looping GIF of the whole demo |
| `reports/animate_charts.py` | draws the animated charts and engine diagram |
| `ci/check_image_libs.py` | release check: an image's model libraries must be exactly the versions in `uv.lock` |

The main training commands are part of the application: `uv run industrial-pulse --help`.
