#!/usr/bin/env bash
# Start the services again after a pause, and show how to sign in.
cd "$(dirname "$0")/.."
[ -f .devcontainer/login.txt ] || { echo "Still setting up. See the setup log."; exit 0; }
docker compose up -d --no-build api worker outbox explainer airflow >/dev/null 2>&1
echo
echo "IndustrialPulse is starting. Open the 'Ports' tab, port 8000, and add /ui/ to the address."
cat .devcontainer/login.txt
echo "Then open Simulator and press Play."
