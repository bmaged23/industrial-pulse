"""The monitoring setup must see every process of both serving paths."""

import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

# Runs in a fresh interpreter: prometheus_client picks multiprocess mode when it is imported
COUNT = """
from industrial_pulse.metrics import PREDICTIONS
PREDICTIONS.labels("ok", "sync").inc()
"""
SCRAPE = """
from fastapi import HTTPException
from starlette.requests import Request
from industrial_pulse.api import app

def get(header=None):
    headers = [(b"authorization", header.encode())] if header else []
    return app.metrics(Request({"type": "http", "headers": headers}))

for header in (None, "Bearer wrong"):
    try:
        get(header)
    except HTTPException as exc:
        assert exc.status_code == 403
    else:
        raise SystemExit("served metrics without the token")
print(get("Bearer t0ken").body.decode())
"""


def _run(code: str, env: dict[str, str]) -> str:
    return subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True
    ).stdout


def test_metrics_add_up_across_processes_and_need_the_token(tmp_path):
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path), "METRICS_TOKEN": "t0ken"}
    _run(COUNT, env)
    _run(COUNT, env)
    out = _run(SCRAPE, env)
    assert 'ip_predictions_total{path="sync",status="ok"} 2.0' in out


def test_prometheus_sends_the_token_and_finds_every_worker():
    jobs = {
        j["job_name"]: j
        for j in yaml.safe_load((ROOT / "infra/prometheus/prometheus.yml").read_text())[
            "scrape_configs"
        ]
    }
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
    assert jobs["api"]["authorization"]["credentials_file"] == "/run/secrets/metrics_token"
    assert "metrics_token" in compose["services"]["prometheus"]["secrets"]
    assert compose["secrets"]["metrics_token"] == {"environment": "METRICS_TOKEN"}
    assert jobs["worker"]["dns_sd_configs"][0]["names"] == ["worker"]
