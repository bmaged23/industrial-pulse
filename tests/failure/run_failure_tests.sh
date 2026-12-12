#!/usr/bin/env bash
# Task 4 failure scenarios on the running Compose stack (2 Kafka workers), ~15 min.
#
#   tests/failure/run_failure_tests.sh     # results in results/streaming/failures-<UTC>/
#
# F1 worker killed (SIGKILL) mid-stream     F2 Kafka broker killed mid-stream
# F3 Postgres down for 40 s, both paths     F4 bad, invalid, late and duplicate messages
# F5 a whole processed batch delivered again
# Every scenario ends with a database check: each event stored exactly once, no gaps.
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT=${OUT:-results/streaming/failures-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
set -a; . ./.env; set +a
export INDUSTRIAL_PULSE_DATA=${INDUSTRIAL_PULSE_DATA:-data}
API=${API:-http://127.0.0.1:${API_PORT:-8000}}
P=industrial-pulse  # Compose project (container name prefix)

py() {
  docker compose run --rm --no-deps -T -v ./tests:/bench:ro --entrypoint python replay "$@" \
    2>/dev/null | tail -1
}
bench() { py /bench/load/stream_bench.py "$@"; }
check() { py /bench/failure/failure_checks.py "$@"; }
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
states() { docker compose ps -a --format '{{.Service}}={{.State}}' | tr '\n' ' '; }

watch_host &
watcher=$!
trap 'kill "$watcher" 2>/dev/null' EXIT
{
  echo "{\"git_sha\": \"$(git rev-parse HEAD)$(git diff --quiet HEAD || echo -dirty)\", \"started\": \"$(date -u +%FT%TZ)\"}"
} >"$OUT/environment.json"

docker compose up -d --no-deps --scale worker=2 worker >/dev/null 2>&1
sleep 15

# F1: SIGKILL one worker 15 s into a 1,500-event stream (30 events/s), start it again 20 s later
ns=$(bench next-ns)
bench prime --engines 50 --ns "$ns" --tag "p$ns" >"$OUT/f1_prime.json"
log "F1 worker kill: stream 1,500 events at 30/s (ns $ns)"
bench kafka --engines 50 --ns "$ns" --tag "k$ns" --rate 30 --duration 50 --stall 240 \
  --label f1_worker_kill >"$OUT/f1_worker_kill.json" &
gen=$!
sleep 15
# Worker numbers change when containers are recreated, so pick one that is running
w1=$(docker ps --filter "name=${P}-worker-" --format '{{.Names}}' | sort | sed -n 1p)
log "F1: SIGKILL $w1 ($(states))"
docker kill -s KILL "$w1" >/dev/null
sleep 20
log "F1: start $w1 again"
docker start "$w1" >/dev/null
wait "$gen"
check integrity --ns "$ns" --sent 1500 >"$OUT/f1_integrity.json"
F1_NS=$ns
log "F1 integrity: $(cat "$OUT/f1_integrity.json")"

# F2: SIGKILL the Kafka broker 15 s into the stream, start it again 10 s later
ns=$(bench next-ns)
bench prime --engines 50 --ns "$ns" --tag "p$ns" >"$OUT/f2_prime.json"
log "F2 broker kill: stream 1,500 events at 30/s (ns $ns)"
bench kafka --engines 50 --ns "$ns" --tag "k$ns" --rate 30 --duration 50 --stall 240 \
  --label f2_broker_kill >"$OUT/f2_broker_kill.json" &
gen=$!
sleep 15
log "F2: SIGKILL ${P}-kafka-1"
docker kill -s KILL "${P}-kafka-1" >/dev/null
sleep 10
log "F2: start ${P}-kafka-1 again"
docker start "${P}-kafka-1" >/dev/null
wait "$gen"
check integrity --ns "$ns" --sent 1500 >"$OUT/f2_integrity.json"
log "F2 integrity: $(cat "$OUT/f2_integrity.json") ($(states))"

# F3: Postgres down for 40 s while both paths receive 10 events/s each
nk=$(bench next-ns)
bench prime --engines 30 --ns "$nk" --tag "p$nk" >"$OUT/f3_prime_kafka.json"
ns_sync=$(bench next-ns)
bench prime --engines 30 --ns "$ns_sync" --tag "p$ns_sync" >"$OUT/f3_prime_sync.json"
log "F3 database outage: Kafka ns $nk and HTTP ns $ns_sync, 10 events/s each for 90 s"
bench kafka --engines 30 --ns "$nk" --tag "k$nk" --rate 10 --duration 90 --stall 300 \
  --label f3_db_outage_kafka >"$OUT/f3_db_outage_kafka.json" &
gen=$!
env BENCH_ENGINES=30 BENCH_NS="$ns_sync" BENCH_RUN_TAG="s$ns_sync" BENCH_START_CYCLE=32 \
  BENCH_RATE_PER_USER=0.3333 uv run locust -f tests/load/locustfile.py --headless -u 30 -r 10 \
  -t 90s --host "$API" --csv "$OUT/locust_f3_sync" --only-summary >"$OUT/locust_f3_sync.log" 2>&1 &
loc=$!
sleep 25
log "F3: stop postgres"
docker stop -t 5 "${P}-postgres-1" >/dev/null
sleep 40
log "F3: start postgres ($(states))"
docker start "${P}-postgres-1" >/dev/null
wait "$loc" || true
wait "$gen"
sleep 5
check integrity --ns "$nk" --sent 900 >"$OUT/f3_integrity_kafka.json"
bench analyze --ns "$ns_sync" --label f3_db_outage_sync >"$OUT/f3_db_outage_sync.json"
log "F3 Kafka integrity: $(cat "$OUT/f3_integrity_kafka.json")"
log "F3 services after: $(states)"

# F4: bad JSON, schema-invalid, late and duplicate messages on the F1 engines
log "F4 poison messages"
check poison --ns "$F1_NS" --tag "k$F1_NS" >"$OUT/f4_poison.json"
log "F4: $(cat "$OUT/f4_poison.json")"

# F5: the first 1,500 events of the F1 batch (same ids) delivered a second time
log "F5 redelivery of the F1 batch"
check integrity --ns "$F1_NS" --sent 1500 >"$OUT/f5_integrity_before.json"
dlq0=$(check dlq-count)
t0=$(date +%s)
bench kafka --engines 50 --ns "$F1_NS" --tag "k$F1_NS" --rate 0 --limit 1500 --stall 5 \
  --label f5_redelivery >"$OUT/f5_redelivery.json"
check wait-lag >"$OUT/f5_lag.json"
log "F5: drained in $(( $(date +%s) - t0 )) s"
check integrity --ns "$F1_NS" --sent 1500 >"$OUT/f5_integrity.json"
echo "{\"dlq_before\": $dlq0, \"dlq_after\": $(check dlq-count)}" >"$OUT/f5_dlq.json"
log "F5 integrity: $(cat "$OUT/f5_integrity.json")"
log "done: $OUT ($(states))"
