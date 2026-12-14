#!/usr/bin/env bash
# Start IndustrialPulse in a GitHub Codespace from the published images, with a demo sign-in.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="${IP_VERSION:-0.2.2}"

random_hex() { od -An -N "$1" -tx1 /dev/urandom | tr -d ' \n'; }

if [ ! -f .env ]; then
  # fresh random passwords for this codespace only; HTTPS, so the session cookie is Secure.
  # Plain shell on purpose: the base image has no Python.
  cp .env.example .env
  chmod 600 .env
  while grep -q 'change-me-' .env; do
    sed -i "0,/change-me-[a-z-]*/s//$(random_hex 16)/" .env
  done
  sed -i "s/^METRICS_TOKEN=$/METRICS_TOKEN=$(random_hex 16)/; s/^COOKIE_SECURE=.*/COOKIE_SECURE=1/" .env
fi

for image in industrial-pulse industrial-pulse-airflow; do
  docker pull "bmaged23/$image:$VERSION"
  docker tag "bmaged23/$image:$VERSION" "$image:local"
done

echo "Starting. The first start downloads the NASA data and trains the model (a few minutes)."
docker compose up -d --no-build api worker outbox explainer airflow

login=.devcontainer/login.txt
if [ ! -f "$login" ]; then
  password="$(random_hex 9)"
  printf '%s\n%s\n' "$password" "$password" | docker compose exec -T api industrial-pulse users add \
    --username demo.engineer --name "Demo Engineer" --engine 'FD001/test/03*' 2>/dev/null
  printf 'username: demo.engineer\npassword: %s\n' "$password" > "$login"
fi
bash .devcontainer/welcome.sh
