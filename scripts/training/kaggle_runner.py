"""Shared helpers for Kaggle kernels: timestamped stage markers, live line-by-line command output,
and a background resource monitor (CPU, RAM, GPU) every 60 s. Everything goes to stdout, which
Kaggle keeps as the kernel log."""

from __future__ import annotations

import subprocess
import threading
import time


def ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


def stage(name: str) -> None:
    log(f"===== STAGE: {name} =====")


def run(cmd: str, cwd: str, env: dict | None = None) -> int:
    """Run a shell command, echoing every output line with a timestamp as it appears."""
    log(f"$ {cmd}")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in proc.stdout:
        print(f"[{ts()}] | {line.rstrip()}", flush=True)
    code = proc.wait()
    log(f"exit code {code} after {time.time() - t0:.0f}s: {cmd[:90]}")
    return code


def _gpu() -> str:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return f"gpu util/mem_used/mem_total/temp = {out}" if out else "gpu n/a"
    except Exception:  # noqa: BLE001 - monitor must never crash the run
        return "gpu n/a"


def start_monitor(period_s: int = 60) -> None:
    def loop() -> None:
        try:
            import psutil
        except ImportError:
            psutil = None
        while True:
            if psutil:
                vm = psutil.virtual_memory()
                ram = f"{vm.used / 2**30:.1f}/{vm.total / 2**30:.1f} GiB"
                log(f"MONITOR cpu {psutil.cpu_percent():.0f}% ram {ram} | {_gpu()}")
            else:
                log(f"MONITOR {_gpu()}")
            time.sleep(period_s)

    threading.Thread(target=loop, daemon=True).start()
