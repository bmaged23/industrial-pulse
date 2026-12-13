#!/usr/bin/env bash
# Start IndustrialPulse in a GitHub Codespace from the published images, with a demo sign-in.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="${IP_VERSION:-0.2.1}"

if [ ! -f .env ]; then
  # fresh random passwords for this codespace only; HTTPS, so the session cookie is Secure
  python3 - <<'PY'
import re, secrets
text = open(".env.example").read()
text = re.sub(r"change-me-[a-z-]+", lambda _: secrets.token_hex(16), text)
text = re.sub(r"(?m)^METRICS_TOKEN=$", "METRICS_TOKEN=" + secrets.token_hex(16), text)
text = re.sub(r"(?m)^COOKIE_SECURE=.*$", "COOKIE_SECURE=1", text)
open(".env", "w").write(text)
PY
  chmod 600 .env
fi

for image in industrial-pulse industrial-pulse-airflow; do
  docker pull "bmaged23/$image:$VERSION"
  docker tag "bmaged23/$image:$VERSION" "$image:local"
done

echo "Starting. The first start downloads the NASA data and trains the model (a few minutes)."
docker compose up -d --no-build api worker outbox explainer airflow

login=.devcontainer/login.txt
if [ ! -f "$login" ]; then
  password="$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')"
  printf '%s\n%s\n' "$password" "$password" | docker compose exec -T api industrial-pulse users add \
    --username demo.engineer --name "Demo Engineer" --engine 'FD001/test/03*'
  printf 'username: demo.engineer\npassword: %s\n' "$password" > "$login"
fi
bash .devcontainer/welcome.sh
