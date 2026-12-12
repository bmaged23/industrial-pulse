# Task 4: Kafka vs synchronous HTTP on the real Docker stack

Run on 2026-12-11/12 on the Docker Compose stack of this repository, on one laptop. The tables below
are printed by `benchmarks/summarize_task4.py` from the result files; nothing is typed by hand.

| What | Folder |
|---|---|
| Performance, final full run | `results/benchmark/task4-20261211T233201Z/` |
| Performance, first complete run (replicate) | `results/benchmark/task4-20261211T203842Z/` |
| Capacity pair again after the index fix (finding 4) | `results/benchmark/task4-20261212T000928Z-after-index-fix/` |
| Failure scenarios | `results/benchmark/failures-20261211T231523Z/` |
| Earlier attempts that are **not** results (host problems), kept as evidence | `task4-20261210T155249Z`, `task4-20261211T092745Z`, and the `contaminated-*`/`overlapped-*` folders inside the first complete run |

## What it shows

Two full passes were measured (the first on a 54,000-row `predictions` table, the final one on
134,000 rows). Claims below hold in both; where the passes disagree, it says so and why.

1. **Equal compute, equal capacity.** Two Kafka workers and two API processes store the same
   number of events per second: 32.2 against 33.9 /s in the first pass, 26.0 against 26.0 /s in the
   final one. Kafka's advantage is not raw speed.
2. **Kafka scales by adding workers, until the database limits it.** 1 to 2 workers: +84 % (first
   pass), +72 % (final). 2 to 4 workers: +42 % (first), +3 % (final). In the final pass Postgres was
   the limit (58 % CPU with 4 workers, while the workers themselves fell to 20 to 49 %), because of
   finding 4 below.
3. **At half capacity (15 events/s) both keep up, and the Kafka path answers faster**: median
   66 to 100 ms against 487 to 572 ms in the two passes.
4. **Under overload (60 events/s offered, about twice capacity) the paths fail differently.** Kafka
   accepted all 3,600 events in the minute in both passes and needed another 88 s (first) or 152 s
   (final) to store them: waiting time grows, nothing is refused. The HTTP clients are held up by
   each answer, so only 1,360 (first) and 1,163 (final) of the 3,600 were accepted in that minute.
5. **No event was lost or stored twice in any of five failure scenarios** (worker killed, broker
   killed, database down, bad/late/duplicate messages, a processed batch delivered again). With the
   database down, the HTTP path returned errors or timeouts for 23 % of its requests.
6. **The benchmark found and fixed four problems in the serving path** (below). The fourth, a
   missing database index, is the reason the two passes differ: it made every event more
   expensive as the table grew. All capacity numbers in the two full passes were measured **before
   that fix**; the capacity pair measured after it is in finding 4.

![Capacity, steady-load latency and overload on the Docker stack](images/streaming_benchmark.png)

*Final full pass, measured before the index fix. Left: events stored per second, from the first send
to the last commit. Middle: end-to-end latency at a steady 15 events/s. Right: events accepted when
60/s were offered for 60 s. The plotted values are in `docs/images/streaming_benchmark.csv`.*

## Setup

- `docker compose up -d`: Postgres 16, Kafka 4.4 (KRaft, one broker, 6 partitions), Redis, the API
  (2 uvicorn processes, 2 CPUs), Kafka workers (1 process each, 2 CPUs), outbox, explainer and
  dashboard. Airflow was stopped during the measurements. Docker Desktop on WSL2 with 12 CPUs and
  8 GB RAM; the laptop has 16 GB.
- Served model: the Task 1 Transformer release built by the bootstrap job inside Docker
  (`release-20261210T152841Z-1be66e`, validation RMSE 21.81), plus the LightGBM anomaly model.
- Load: a virtual FD001 fleet built from the real training trajectories (`streaming/traces.py`).
  Locust drives the HTTP path (`benchmarks/locustfile.py`), `benchmarks/stream_bench.py` drives the
  Kafka path. Both send the same events.
- Every run uses new engines. Their first 31 cycles are warm-up (the release needs 31 cycles of
  history before the model runs). They are sent first and not measured, so every measured event
  is a real prediction.
- Reproduce: `docker compose up -d`, then `benchmarks/run_task4.sh` (about 27 min) and
  `benchmarks/failure_scenarios.sh` (about 12 min).

**What is measured.** Latency is the time from the moment an event is sent to the moment the
transaction that stores its prediction commits. Both paths are measured the same way, from
Postgres: `event_time` is stamped just before sending, and the commit time comes from
`pg_xact_commit_timestamp` (`track_commit_timestamp = on` in `compose.yaml`). All containers share
one kernel clock. Throughput is stored events divided by the time from the first send to the last
commit. The Kafka burst runs send 2,000 events in under a second, so their latency is mostly time
spent waiting in the topic; compare them by throughput. The steady-load runs are the fair latency
comparison.

**Host activity.** Every script samples the laptop every 12 s (`host_activity.csv`): Ubuntu load,
the busiest Ubuntu process, and total Windows CPU. This exists because an earlier attempt was
spoiled by other jobs on the same laptop (see "Run history").

## Results: performance

| Run | Stored | Throughput | Latency p50 | p95 | p99 | Drain after last send | CPU (% of one core) |
|---|---:|---:|---:|---:|---:|---:|---|
| Kafka, 1 worker, burst of 2,000 | 2,000 | 15.1 /s | 68.6 s | 126.5 s | 131.4 s | 133 s | postgres 26, worker-1 64 |
| Kafka, 2 workers, burst of 2,000 | 2,000 | 26.0 /s | 33.9 s | 68.6 s | 75.3 s | 77 s | postgres 46, worker-1 61, worker-2 48 |
| Kafka, 4 workers, burst of 2,000 | 2,000 | 26.7 /s | 37.5 s | 69.8 s | 73.5 s | 75 s | postgres 58, worker-1 49, worker-2 24, worker-3 20, worker-4 45 |
| HTTP, 2 API processes, 50 clients, closed loop | 1,605 | 26.0 /s | 1,515 ms | 3,180 ms | 4,836 ms | 3 s | api 144, postgres 52 |
| Steady 15 events/s: Kafka, 2 workers | 1,800 | 15.0 /s | 66 ms | 145 ms | 319 ms | 0 s | postgres 60, worker-1 33, worker-2 28 |
| Steady 15 events/s: HTTP, 2 API processes | 1,799 | 15.2 /s | 572 ms | 1,256 ms | 2,096 ms | 1 s | api 75, postgres 68 |
| Overload 60 events/s for 60 s: Kafka, 2 workers | 3,600 | 17.0 /s | 66.9 s | 145.4 s | 150.6 s | 152 s | postgres 90, worker-1 44, worker-2 44 |
| Overload 60 events/s for 60 s: HTTP, 2 API processes | 1,163 | 18.1 /s | 5,054 ms | 6,081 ms | 6,613 ms | 5 s | api 93, postgres 97 |

*Host activity during this pass: 51 samples: Ubuntu load (1 min) median 2.2, max 3.8; Windows CPU median 26 %, max 82 %; busiest Ubuntu processes (peak % of one core): docker-+ 13 %, 2.1.346 10 %, docker 8 %, locust 5 %, python 4 %.*

How to read it (final full pass; the first pass in the Replicate table):

- **Capacity.** HTTP with 2 API processes (50 clients, closed loop) stores about the same per
  second as Kafka with 2 workers. As workers are added, each worker's CPU falls (64 % of a core with
  one worker, 20 to 49 % with four) while Postgres rises (26 % to 58 %): the shared database, not
  the model, sets the limit.
- **Steady load.** Both stored every event with no backlog. The Kafka workers used less CPU per
  event than the API (about 41 ms against 49 ms). The Kafka median is about nine times lower and
  its p99 about six times lower. I did not isolate why the HTTP median is higher.
- **Overload.** Kafka's latency (median 67 s) is queue waiting: the topic absorbed 3,600 events
  that the two workers cleared 152 s after the last send. For the HTTP path the clients wait for
  each answer, so they simply sent fewer events (1,163 stored). A sensor that cannot wait would
  have to buffer or drop the rest. I did not model such clients.
- **Run-to-run variation.** Throughput under saturation differs by 14 to 42 % between the two
  passes. The cause is the table size (finding 4), not noise: the throughput of the two unsaturated
  steady-load rows agrees to within 1 %, and the same configuration measured after the fix recovered
  (finding 4).

**Replicate: the first full pass against the final one.** The final pass has a host-activity
record for every row. The first pass has one only for its steady-load rows (repeated on a quiet
host); its burst and capacity rows ran at 22:39 to 22:50, before the other jobs I know of started
(22:50 to 23:15), and its overload rows at 23:17 to 23:23, just after them:

| Run | Throughput, first run | Throughput, final run | Difference | p50, first run | p50, final run |
|---|---:|---:|---:|---:|---:|
| Kafka, 1 worker, burst of 2,000 | 17.5 /s | 15.1 /s | -14 % | 58.1 s | 68.6 s |
| Kafka, 2 workers, burst of 2,000 | 32.2 /s | 26.0 /s | -19 % | 30.3 s | 33.9 s |
| Kafka, 4 workers, burst of 2,000 | 45.7 /s | 26.7 /s | -42 % | 18.0 s | 37.5 s |
| HTTP, 2 API processes, 50 clients, closed loop | 33.9 /s | 26.0 /s | -23 % | 1,456 ms | 1,515 ms |
| Steady 15 events/s: Kafka, 2 workers | 15.0 /s | 15.0 /s | +0 % | 100 ms | 66 ms |
| Steady 15 events/s: HTTP, 2 API processes | 15.2 /s | 15.2 /s | -0 % | 487 ms | 572 ms |
| Overload 60 events/s for 60 s: Kafka, 2 workers | 24.3 /s | 17.0 /s | -30 % | 45.9 s | 66.9 s |
| Overload 60 events/s for 60 s: HTTP, 2 API processes | 21.4 /s | 18.1 /s | -15 % | 4,004 ms | 5,054 ms |

## Results: failure scenarios

`benchmarks/failure_scenarios.sh`. Every scenario ends with a database check: every event that was
sent is stored exactly once and no engine has a gap in its cycles (`benchmarks/failure_checks.py`).

| Scenario | Sent | Stored | Lost | Stored twice | Engines with gaps | Max latency | Drain after last send |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 one of 2 workers killed (SIGKILL), restarted 20 s later | 1,500 | 1,500 | 0 | 0 | 0 | 67.5 s | 46 s |
| F2 Kafka broker killed (SIGKILL), restarted 10 s later | 1,500 | 1,500 | 0 | 0 | 0 | 109.3 s | 90 s |
| F3 Postgres stopped for about 40 s: Kafka path | 900 | 900 | 0 | 0 | 0 | 95.5 s | 41 s |
| F3 Postgres stopped for about 40 s: HTTP path | n/a | 546 | n/a | n/a | n/a | 40.1 s | 0 s |

*Host activity during the failure scenarios: 47 samples: Ubuntu load (1 min) median 1.9, max 3.6; Windows CPU median 29 %, max 68 %; busiest Ubuntu processes (peak % of one core): docker-+ 15 %, 2.1.346 10 %, docker 5 %, locust 2 %, systemd+ 1 %.*

- **F1, worker killed.** One of the two workers was killed with SIGKILL 15 s into a stream of 1,500
  events (30/s) and restarted 21 s later. The other worker kept going; the dead worker's events
  waited for its return. Nothing lost.
- **F2, broker killed.** The Kafka broker was killed with SIGKILL and started again about 10 s
  later. Nothing was processed for about 75 s: Kafka needed time to recover its logs after the
  kill, the workers' consumer-group session timed out (45 s without an answer), and a worker whose
  offset commit then failed (`NOT_COORDINATOR`) exited and was restarted by Docker. Processing then
  resumed at about 28 events/s until the backlog was gone. An event whose offset commit failed after
  its prediction was stored is delivered again and skipped by its event id, as F5 shows directly.
- **F3, database down.** Postgres was stopped for about 40 s while the Kafka path and the HTTP
  path both received 10 events/s. Kafka kept all 900 events in the topic, the workers retried, and
  every event was stored when the database returned. The HTTP path answered 132 of 582 requests
  with an error (14 times HTTP 500, 118 times no answer within the client's 10 s timeout). 546
  events were stored in the end, 96 more than the successful answers, so some timed-out requests
  were still committed after the database came back. A client that retries after a timeout
  therefore has to resend the same event id, which both paths deduplicate (same processor).
- **F4, bad messages.** 5 invalid JSON, 5 schema-invalid, 5 late (cycle 5 of engines that
  were long past it) and 5 exact duplicates. The dead-letter topic received exactly the 15 bad, invalid and
  late messages; the duplicates were skipped; the prediction count did not change (3,050 before and
  after); the consumers had no lag afterwards.
- **F5, delivered again.** The first 1,500 events of F1 were sent a second time with the same ids,
  after they were already stored. All 1,500 were recognised and skipped: still 1,500 predictions,
  none twice, dead-letter topic unchanged (60 before and after).

## What the benchmark found and fixed

Profiling the stack found four problems in the serving path; the first three before the
comparison, the fourth after it.

**1. Idle PyTorch threads took half the API's CPU** (*calibration*). Serving never set a thread
count, so each process started 6 PyTorch threads inside a 2-CPU container. With 2 API processes,
the idle threads spin and take CPU from the request being served. A single process does not show
it: the same prediction takes 36 ms with 1, 2 or 6 threads.

| API, 8 clients | Requests/s | API CPU | CPU per request |
|---|---|---|---|
| default threads | 13.1 | 196 % | 150 ms |
| `OMP_NUM_THREADS=1` | 16.5 | 119 % | **72 ms** |

**2. Concurrent requests fought over Python's lock** (*calibration*). The prediction is
CPU-bound Python, and only one thread per process runs Python at a time (the GIL). Running 10 or
more requests at once per process only added switching cost. The fix is one prediction at a time
per process (`state.compute` in `api/app.py`); other requests wait their turn. The Kafka worker
already behaves this way, because it processes one event at a time.

| API, 50 clients, closed loop | Requests/s | p50 | p95 | p99 |
|---|---|---|---|---|
| before | 12.2 | 3.9 s | 5.1 s | 5.4 s |
| one prediction at a time per process | **31.8** | 1.5 s | 1.7 s | 1.9 s |

**3. The anomaly model printed a warning on every prediction.** LightGBM 4.6 reports feature
names even for a model trained on a plain array, so scikit-learn warns on each call. The columns
are aligned, so the warning is filtered. The model also kept its training setting of 4 threads
(`n_jobs=4`); serving now resets it to 1 (`registry/bundle.py`). In a single process this makes
no measurable difference (39 to 42 ms either way), and I did not measure it separately inside
Docker; the single-thread setting is kept as the safe choice.

**4. A missing index made every event more expensive as the table grew.** The processor checks
for a duplicate by event id (`_existing`, twice per event), but `predictions.event_id` had no
index, so each check scanned the whole table. Found because the final pass was slower than the
first with Postgres using twice the CPU per event: `pg_stat_user_tables` showed 114,415 sequential
scans of `predictions` (10 billion rows read) against 1,290 index scans. The same 400-event burst
with two workers on the 168,000-row table, first without and then with the index:

| 2 workers, 400-event burst, 168,000 rows | Events/s | Sequential scans of `predictions` |
|---|---:|---:|
| without the index | 19.1 | 3,053 |
| with it (`ix_predictions_event_id`) | 28.2 and 29.5 (two runs) | 15 |

The fix is the index in `storage/schema.py` and migration `0003` (written so it is safe on a
database where the index already exists); `tests/unit/test_storage_indexes.py` checks the query
plan and the migration. The capacity pair measured again on the indexed database:

| Run | Throughput, final pass, before the fix | Throughput, after the fix | Difference | p50, final pass, before the fix | p50, after the fix |
|---|---:|---:|---:|---:|---:|
| Kafka, 2 workers, burst of 2,000 | 26.0 /s | 36.3 /s | +39 % | 33.9 s | 29.1 s |
| HTTP, 2 API processes, 50 clients, closed loop | 26.0 /s | 32.4 /s | +25 % | 1,515 ms | 1,410 ms |

The *calibration* tables are back-to-back pairs measured minutes apart on a host that was
partly swapping, so the before/after comparisons hold but their absolute speeds do not; the
final tables above were measured on a quiet host.

Where the time goes (one worker, *calibration*): about 72 ms per event in total. About 36 ms is
the prediction itself, and two thirds of that is pandas rebuilding rolling features over 31 rows;
the Transformer is about 2.5 ms. The rest is the durable database transaction and the Kafka
offset commit. A NumPy feature path would be the next optimisation.

## Run history (what went wrong, and why the earlier numbers are not used)

- **Attempt 1 (2026-12-10)**: a 40 s Kafka broker pause during the 4-worker run (the broker's own
  heartbeat timed out, most likely on disk writes, because C: was 99 % full). One worker lost its
  group session after 45 s, Kafka removed it, and its partitions went to the other three: **all
  2,000 events were stored, none twice**. The HTTP run happened while the laptop was swapping.
  The disk guard then stopped the stack when C: fell below 1.5 GB. Cause: WSL could use 12 GB of the
  laptop's 16 GB, so Windows paged heavily and grew `pagefile.sys` to 11 GB on C:. Fix: WSL limited
  to 8 GB with `autoMemoryReclaim`, the page file moved to D:, Docker's disk compacted.
- **Attempt 2 (2026-12-11)**: after a restart that did not yet fix it, 2 workers took 394 s for
  2,000 events, HTTP ran at 11.9 events/s, 166 requests failed, and C: filled up to 8 MB.
- **Attempt 3**: after the fixes, the first steady-load runs overlapped another project installing a
  9 GB Python environment, and the second overlapped a video job; both were discarded
  (`contaminated-by-other-session/`, `overlapped-with-other-job/`). That is why every script now
  records host activity.
- **Postgres did not restart** once after Docker Desktop was restarted: a stale bind mount for the
  init script (`/docker-entrypoint-initdb.d/10-init-databases.sh`). Recreating the container fixed
  it; the data volume was untouched (98,534 predictions still there).
- **The final full pass and the index finding (2026-12-12)**: the final pass, the first with host
  recording on every row, was 14 to 42 % slower than the first pass under saturation, with Postgres
  at twice the CPU per event. That led to the missing index (finding 4). The measured capacity
  numbers in both full passes therefore predate the fix; only the 2-worker and HTTP pair was
  measured again after it.
- **Failure scenarios, first run**: F4 stopped with a timeout in my own lag check (it called the
  admin API, which timed out); the check now asks the broker for committed offsets directly. F5
  also sent every cycle instead of the first 1,500 events (a missing `--limit`). Both were fixed and
  the scenarios were run again from the start with host recording on. The first run's folder
  (`failures-20261211T222151Z`) is kept with a note: all its integrity checks passed too, but the
  host was slower then, so its recovery times are not used.

## Limits

All capacity numbers except the post-fix pair were measured before the index fix, so they
understate what the stack does now; a full pass after the fix has not been run yet. One laptop: the load generators share CPUs with the system under test, and there is one Kafka
broker (replication factor 1), so "the broker fails" means the whole bus is down. Each
configuration was measured once per run (two runs for the performance table); differences under
about 10 % should not be read as real. Locust clients wait for each answer (closed loop), so under
overload the HTTP path also slows down the senders. That is how a synchronous client behaves,
and the report says so instead of hiding it. The traffic is a replay of simulated C-MAPSS engines,
not real plant traffic. Workers exit when they lose the consumer-group session for longer than the
45 s session timeout and rely on Docker's restart policy; an in-process rejoin would shorten the
broker-failure stall (about 75 s in F2) and is the obvious next improvement.

## Next steps

1. Rebuild the images (they predate migration `0003`) and run `benchmarks/run_task4.sh` and
   `benchmarks/failure_scenarios.sh` again on the indexed database, then replace the tables above.
2. Let a worker rejoin its consumer group in the same process instead of exiting, to shorten the
   broker-failure stall.
3. Replace the pandas rolling features with a NumPy path (about two thirds of the prediction time).
4. Check the monitoring profile (Prometheus and Grafana) against this stack.
