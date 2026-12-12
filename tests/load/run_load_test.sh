#!/usr/bin/env bash
# Task 4 benchmark: synchronous HTTP (path A) vs Kafka (path B) on the running Compose stack.
#
#   docker compose up -d            # core stack, release built
#   uv sync --extra bench           # Locust on the host
#   tests/load/run_load_test.sh         # ~25 min; results in results/streaming/load-<UTC>/
#
# Both paths replay the same virtual FD001 fleet and are measured the same way, from Postgres:
# event sent -> prediction committed (tests/load/stream_bench.py). Each run uses fresh engines;
# their warm-up cycles are sent first and not measured. Equal compute: the API runs 2 uvicorn
# processes, the Kafka path 2 workers (except in the scale-out runs).
set -euo pipefail
cd "$(dirname "$0")/../.."
# STEPS="burst closed steady over" (default all) runs only some parts, e.g. to repeat one;
# WORKER_COUNTS="2" limits the burst step to that many workers.
want() { [ -z "${STEPS:-}" ] || [[ " $STEPS " == *" $1 "* ]]; }

OUT=${OUT:-results/streaming/load-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
set -a; . ./.env; set +a
export INDUSTRIAL_PULSE_DATA=${INDUSTRIAL_PULSE_DATA:-data}
API=${API:-http://127.0.0.1:${API_PORT:-8000}}

bench() {  # stream_bench.py inside the Compose network (broker and Postgres are internal)
  docker compose run --rm --no-deps -T -v ./tests:/bench:ro --entrypoint python replay \
    /bench/load/stream_bench.py "$@" 2>/dev/null | tail -1
}
workers() {
  docker compose up -d --no-deps --scale worker="$1" worker >/dev/null 2>&1
  sleep 15  # consumer-group rebalance
}
sample_cpu() {  # container CPU %, every ~2 s, until killed
  while :; do
    docker stats --no-stream --format '{{.Name}},{{.CPUPerc}}' | sed "s/^/$(date +%s),/"
  done >>"$1"
}
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/run.log"; }
watch_host() {  # every ~15 s: time, Ubuntu load, busiest Ubuntu process, Windows CPU % (to spot other jobs)
  echo "t,ubuntu_load1,busiest_ubuntu_process,windows_cpu_pct" >>"$OUT/host_activity.csv"
  while :; do
    top1=$(top -b -n 2 -d 1 -o %CPU 2>/dev/null | awk '/^top -/{n++} n==2 && $1 ~ /^[0-9]+$/ {print $9 "%:" $12; exit}')
    win=$(powershell.exe -NoProfile -c "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average" 2>/dev/null | tr -d '\r')
    echo "$(date +%s),$(cut -d' ' -f1 /proc/loadavg),${top1},${win}" >>"$OUT/host_activity.csv"
    sleep 12
  done
}

measure() {  # measure <label> <path> <cmd...>: run with CPU sampling, keep the JSON line
  local label=$1 path=$2; shift 2
  sample_cpu "$OUT/cpu_${label}.csv" &
  local sampler=$!
  local t0; t0=$(date +%s)
  "$@" || log "$label: load generator exited with code $? (failed requests are counted in the results)"
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
  echo "{\"label\": \"$label\", \"path\": \"$path\", \"t0\": $t0, \"t1\": $(date +%s)}" \
    >"$OUT/window_${label}.json"
}

kafka_run() {  # kafka_run <label> <engines> <extra stream_bench args...>
  local label=$1 n=$2; shift 2
  local ns; ns=$(bench next-ns)
  log "$label: prime $n engines (ns $ns)"
  bench prime --engines "$n" --ns "$ns" --tag "p$ns" >"$OUT/prime_${label}.json"
  log "$label: measured Kafka run $*"
  measure "$label" kafka bench kafka --engines "$n" --ns "$ns" --tag "k$ns" --label "$label" "$@" \
    >"$OUT/${label}.json.tmp"
  mv "$OUT/${label}.json.tmp" "$OUT/${label}.json"
}

sync_run() {  # sync_run <label> <users> <rate_per_user (0 = closed loop)> <seconds>
  local label=$1 n=$2 rate=$3 secs=$4
  local ns; ns=$(bench next-ns)
  log "$label: prime $n engines (ns $ns)"
  bench prime --engines "$n" --ns "$ns" --tag "p$ns" >"$OUT/prime_${label}.json"
  log "$label: Locust $n users, ${rate}/s each, ${secs}s"
  measure "$label" sync env BENCH_ENGINES="$n" BENCH_NS="$ns" BENCH_RUN_TAG="s$ns" \
    BENCH_START_CYCLE=32 BENCH_RATE_PER_USER="$rate" \
    uv run locust -f tests/load/locustfile.py --headless -u "$n" -r $((n / 5 > 0 ? n / 5 : 1)) \
    -t "${secs}s" --host "$API" --csv "$OUT/locust_${label}" --only-summary \
    >"$OUT/locust_${label}.log" 2>&1
  sleep 5  # requests cut off by the time limit may still commit
  bench analyze --ns "$ns" --label "$label" >"$OUT/${label}.json"
}

{
  echo "{\"git_sha\": \"$(git rev-parse HEAD)$(git diff --quiet HEAD || echo -dirty)\", \"started\": \"$(date -u +%FT%TZ)\","
  echo " \"docker\": \"$(docker info --format '{{.NCPU}} CPUs, {{.MemTotal}} B')\","
  echo " \"release\": \"$(docker compose exec -T api sh -c 'cat /artifacts/releases/CURRENT' 2>/dev/null)\"}"
} >"$OUT/environment${ENV_SUFFIX:-}.json"

watch_host &
watcher=$!
trap 'kill "$watcher" 2>/dev/null' EXIT

# 1. Kafka scale-out: the same 2,000-event burst (50 engines x 40 cycles) with 1, 2 and 4 workers
if want burst; then
  for w in ${WORKER_COUNTS:-1 2 4}; do
    workers "$w"
    kafka_run "kafka_burst_${w}w" 50 --cycles 40
  done
fi
workers 2

# 2. Capacity at equal compute: Kafka burst above (2 workers) vs HTTP closed loop, 50 clients
want closed && sync_run sync_closed_50 50 0 60

# 3. Steady load at about half capacity: 100 engines, 15 events/s in total, 120 s
if want steady; then
  kafka_run kafka_steady_15 100 --rate 15 --duration 120
  sync_run sync_steady_15 100 0.15 120
fi

# 4. Overload at about twice capacity: 100 engines, 60 events/s in total, 60 s
if want over; then
  kafka_run kafka_over_60 100 --rate 60 --duration 60
  sync_run sync_over_60 100 0.6 60
fi

log "done: $OUT"
