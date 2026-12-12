#!/usr/bin/env bash
# Trains the FD002-FD004 tabular remaining-life models one after another.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
for s in fd002 fd003 fd004; do
  uv run industrial-pulse train rul --config "configs/rul/tabular_${s}.yaml" > "logs/train_${s}_tabular.log" 2>&1
done
