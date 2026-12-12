# Tests

[Back to the main README](../README.md)

| Folder | Kind | Run |
|---|---|---|
| `unit/` | single modules: data, features, metrics, models, gates | `uv run pytest tests/unit` |
| `integration/` | API, console, stream processor, retraining | `uv run pytest tests/integration` |
| `e2e/` | the whole pipeline on synthetic data | `uv run pytest tests/e2e` |
| `fixtures/` | synthetic data used by the tests | |
| `load/` | load test of the running Docker stack: Kafka against HTTP | `tests/load/run_load_test.sh` |
| `failure/` | failure tests of the running Docker stack | `tests/failure/run_failure_tests.sh` |

All unit, integration and end-to-end tests: `uv run pytest -q -m "not real_data"`. The load and failure tests need
`docker compose up -d` first; results go to [`results/streaming/`](../results/README.md).

| File | What it does |
|---|---|
| `load/run_load_test.sh` | runs every load scenario |
| `load/stream_bench.py` | sends events through Kafka and measures delay |
| `load/locustfile.py` | sends the same events over HTTP |
| `load/summarize_results.py` | turns result files into tables and a chart |
| `load/thread_probe.py` | measures the effect of thread settings |
| `failure/run_failure_tests.sh` | kills workers, broker and database; sends bad and repeated messages |
| `failure/failure_checks.py` | checks that each event is stored exactly once |
