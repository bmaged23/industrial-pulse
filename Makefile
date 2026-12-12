# IndustrialPulse common commands. Real-data targets need the NASA archive (make data).
UV ?= uv
RUN = $(UV) run industrial-pulse

.PHONY: setup data train evaluate test lint format demo benchmark stop clean-results

setup:            ## install the locked environment (CPU PyTorch)
	$(UV) sync --locked --extra torch

data:             ## download + verify the archive, prepare all subsets and the split
	$(RUN) data fetch
	$(RUN) data prepare --config configs/data/all.yaml

train:            ## FD001 tabular + sequence models (CPU)
	$(RUN) train rul --config configs/rul/baselines.yaml
	$(RUN) train rul --config configs/rul/sequence_fd001.yaml

evaluate:         ## show validation summary of the latest tabular run
	$(RUN) evaluate rul --run-dir $$(ls -d results/rul/rul-fd001-tabular-* | tail -1) --split validation

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

format:
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

demo:             ## core Docker Compose demo
	docker compose up --build -d

benchmark:
	@echo "Streaming benchmark is added in milestone M8; see docs/development/status.md"

stop:
	docker compose down
