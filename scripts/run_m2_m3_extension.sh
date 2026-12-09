#!/usr/bin/env bash
# Runs the FD002-FD004 tabular benchmarks sequentially (used for milestone M2/M3 evidence).
set -euo pipefail
cd "$(dirname "$0")/.."
for s in fd002 fd003 fd004; do
  uv run industrial-pulse train rul --config "configs/rul/tabular_${s}.yaml" > "logs/m2_${s}_tabular.log" 2>&1
done
