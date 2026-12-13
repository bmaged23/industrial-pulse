# Streaming: Kafka vs HTTP, and what survives failures

[Back to the main README](../../README.md) | [All evaluations](README.md)

Run on 2026-12-11 and 12 on the Docker Compose stack of this repository, on one laptop. The tables below
are printed by `tests/load/summarize_results.py` from the result files; nothing is typed by hand.

| What | Folder |
|---|---|
| Performance, full run on the indexed database (the numbers below) | `results/streaming/load-test-final/` |
| Failure scenarios | `results/streaming/failure-test-final/` |
| Two full runs and one capacity pair before and around the index fix (finding 4), in `results/streaming/earlier-runs/` | `task4-20261211T233201Z`, `task4-20261211T203842Z`, `task4-20261212T000928Z-after-index-fix` |
| Earlier failure runs | `failures-20261211T231523Z`, `failures-20261211T222151Z` , same folder |
| Attempts that are **not** results (host problems), kept as evidence | `task4-20261210T155249Z`, `task4-20261211T092745Z`, and the `contaminated-*`/`overlapped-*` folders inside `task4-20261211T203842Z` |

## What it shows

1. **Kafka and HTTP have similar capacity on equal compute.** Two Kafka workers stored 27.9 events/s
   and two API processes 35.0 /s in the full run; an earlier pair on the indexed database gave 36.3
   against 32.4 /s. Which one is ahead changed between runs, so neither is claimed to be faster.
2. **Kafka scales by adding workers.** 18.6, 27.9 and 45.9 events/s with 1, 2 and 4 workers.
   Postgres stayed at 11 to 16 % of a core in these runs, so it is no longer the limit.
3. **At about half capacity (15 events/s) both keep up, and the Kafka path answers faster**: median
   55 ms against 328 ms, p99 498 ms against 781 ms.
4. **Under overload (60 events/s offered) the paths fail differently.** Kafka accepted all 3,600
   events in the minute and needed another 48 s to store them: waiting time grows, nothing is
   refused. The HTTP clients are held up by each answer, so only 2,124 events were accepted.
5. **No event was lost or stored twice in any of five failure scenarios** (worker killed, broker
   killed, database down, bad/late/duplicate messages, a processed batch delivered again). With the
   database down, the HTTP path returned errors or timeouts for 24 % of its requests.
6. **The benchmark found and fixed four problems in the serving path** (below). The fourth, a
   missing database index, made every event more expensive as the table grew.

![Capacity, steady-load latency and overload on the Docker stack](../images/charts/streaming_load_test.gif)

*Full run on the indexed database. Left: events stored per second, from the first send to the last
commit. Middle: end-to-end latency at a steady 15 events/s. Right: events accepted when 60/s were
offered for 60 s. The plotted values are in `docs/images/charts/streaming_load_test.csv`.*

## Setup

- `docker compose up -d`: Postgres 16, Kafka 4.4 (KRaft, one broker, 6 partitions), Redis, the API
  (2 uvicorn processes, 2 CPUs), Kafka workers (1 process each, 2 CPUs), outbox, explainer and
  dashboard. Airflow was stopped during the measurements. Docker Desktop on WSL2 with 12 CPUs and
  8 GB RAM; the laptop has 16 GB.
- Served model: the Task 1 Transformer release built by the bootstrap job inside Docker
  (`release-20261210T152841Z-1be66e`, validation RMSE 21.81), plus the LightGBM anomaly model.
- Load: a virtual FD001 fleet built from the real training trajectories (`streaming/traces.py`).
  Locust drives the HTTP path (`tests/load/locustfile.py`), `tests/load/stream_bench.py` drives the
  Kafka path. Both send the same events.
- Every run uses new engines. Their first 31 cycles are warm-up (the release needs 31 cycles of
  history before the model runs). They are sent first and not measured, so every measured event
  is a real prediction.
- Reproduce: `docker compose up -d`, then `tests/load/run_load_test.sh` (about 27 min) and
  `tests/failure/run_failure_tests.sh` (about 12 min).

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
| Kafka, 1 worker, burst of 2,000 | 2,000 | 18.6 /s | 55.6 s | 102.1 s | 106.4 s | 108 s | postgres 11, worker-2 81 |
| Kafka, 2 workers, burst of 2,000 | 2,000 | 27.9 /s | 28.5 s | 65.6 s | 70.6 s | 72 s | postgres 12, worker-2 73, worker-3 53 |
| Kafka, 4 workers, burst of 2,000 | 2,000 | 45.9 /s | 16.5 s | 39.5 s | 42.5 s | 44 s | postgres 16, worker-2 44, worker-3 63, worker-4 59, worker-5 33 |
| HTTP, 2 API processes, 50 clients, closed loop | 2,118 | 35.0 /s | 1,223 ms | 1,903 ms | 1,980 ms | 1 s | api 184 |
| Steady 15 events/s: Kafka, 2 workers | 1,800 | 15.0 /s | 55 ms | 137 ms | 498 ms | 0 s | worker-2 32, worker-3 35 |
| Steady 15 events/s: HTTP, 2 API processes | 1,800 | 15.3 /s | 328 ms | 621 ms | 781 ms | 1 s | api 80 |
| Overload 60 events/s for 60 s: Kafka, 2 workers | 3,600 | 33.2 /s | 18.9 s | 44.9 s | 47.4 s | 48 s | worker-2 77, worker-3 64 |
| Overload 60 events/s for 60 s: HTTP, 2 API processes | 2,124 | 34.5 /s | 2,652 ms | 3,055 ms | 3,287 ms | 3 s | api 178, postgres 9 |

*Host activity during this run: 94 samples: Ubuntu load (1 min) median 2.3, max 3.8; Windows CPU median 27 %, max 70 %; busiest Ubuntu processes (peak % of one core): docker-+ 13 %, docker 7 %, 2.1.346 6 %, locust 6 %, claude 5 % The laptop was on charger power throughout.*

How to read it:

- **Capacity.** Each worker or API process runs one prediction at a time, so capacity follows the
  number of processes and how evenly the 100 engines spread over the 6 partitions. The two
  measurements of the 2-worker case on the indexed database (27.9 and 36.3 /s) differ by 30 %,
  which is why small gaps between Kafka and HTTP are not read as real.
- **Steady load.** Both stored every event with no backlog. The Kafka workers used a little less
  CPU per event than the API (about 45 ms against 52 ms). The Kafka median is about six times lower
  and its p99 about 1.6 times lower. I did not isolate why the HTTP median is higher.
- **Overload.** Kafka's latency (median 19 s) is queue waiting: the topic absorbed 3,600 events
  that the two workers cleared 48 s after the last send. For the HTTP path the clients wait for
  each answer, so they simply sent fewer events (2,124 stored). A sensor that cannot wait would
  have to buffer or drop the rest. I did not model such clients.

## Results: failure scenarios

`tests/failure/run_failure_tests.sh`. Every scenario ends with a database check: every event that was
sent is stored exactly once and no engine has a gap in its cycles (`tests/failure/failure_checks.py`).

| Scenario | Sent | Stored | Lost | Stored twice | Engines with gaps | Max latency | Drain after last send |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 one of 2 workers killed (SIGKILL), restarted 20 s later | 1,500 | 1,500 | 0 | 0 | 0 | 67.9 s | 38 s |
| F2 Kafka broker killed (SIGKILL), restarted 10 s later | 1,500 | 1,500 | 0 | 0 | 0 | 100.2 s | 76 s |
| F3 Postgres stopped for about 40 s: Kafka path | 900 | 900 | 0 | 0 | 0 | 93.4 s | 32 s |
| F3 Postgres stopped for about 40 s: HTTP path | n/a | 520 | n/a | n/a | n/a | 43.1 s | 0 s |

*Host activity during the failure scenarios: 40 samples: Ubuntu load (1 min) median 2.0, max 2.5; Windows CPU median 28 %, max 69 %; busiest Ubuntu processes (peak % of one core): docker-+ 9 %, 2.1.346 6 %, docker 6 %, claude 3 %, locust 3 %*

- **F1, worker killed.** One of the two workers was killed with SIGKILL 15 s into a stream of 1,500
  events (30/s) and restarted 21 s later. The other worker kept going; the dead worker's events
  waited for its return. Nothing lost.
- **F2, broker killed.** The Kafka broker was killed with SIGKILL and started again about 10 s
  later. Nothing was processed for about 77 s. About 30 s after the kill, the offset commit of
  both workers failed (`NOT_COORDINATOR`); both exited and Docker restarted them. Processing then
  resumed until the backlog was gone. An event whose offset commit failed after its prediction was
  stored is delivered again and skipped by its event id, as F5 shows directly.
- **F3, database down.** Postgres was stopped for about 40 s while the Kafka path and the HTTP
  path both received 10 events/s. Kafka kept all 900 events in the topic, the workers retried, and
  every event was stored when the database returned. The HTTP path answered 134 of 561 requests
  with an error (14 times HTTP 500, 120 times no answer within the client's 10 s timeout). 520
  events were stored in the end, 93 more than the successful answers, so some failed requests
  were still committed. A client that retries after a timeout therefore has to resend the same
  event id, which both paths deduplicate (same processor).
- **F4, bad messages.** 5 invalid JSON, 5 schema-invalid, 5 late (cycle 5 of engines that
  were long past it) and 5 exact duplicates. The dead-letter topic received exactly the 15 bad,
  invalid and late messages; the duplicates were skipped; the prediction count did not change
  (3,050 before and after); the consumers had no lag afterwards.
- **F5, delivered again.** The first 1,500 events of F1 were sent a second time with the same ids,
  after they were already stored. All 1,500 were recognised and skipped: still 1,500 predictions,
  none twice, dead-letter topic unchanged (75 before and after).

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

The full run before the fix (`task4-20261211T233201Z`, 134,000 rows) against the full run after it
(`results/streaming/load-test-final`, about 190,000 rows):

| Run | Throughput, before the fix | Throughput, after the fix | Difference | p50, before the fix | p50, after the fix |
|---|---:|---:|---:|---:|---:|
| Kafka, 1 worker, burst of 2,000 | 15.1 /s | 18.6 /s | +23 % | 68.6 s | 55.6 s |
| Kafka, 2 workers, burst of 2,000 | 26.0 /s | 27.9 /s | +7 % | 33.9 s | 28.5 s |
| Kafka, 4 workers, burst of 2,000 | 26.7 /s | 45.9 /s | +72 % | 37.5 s | 16.5 s |
| HTTP, 2 API processes, 50 clients, closed loop | 26.0 /s | 35.0 /s | +35 % | 1,515 ms | 1,223 ms |
| Steady 15 events/s: Kafka, 2 workers | 15.0 /s | 15.0 /s | +0 % | 66 ms | 55 ms |
| Steady 15 events/s: HTTP, 2 API processes | 15.2 /s | 15.3 /s | +0 % | 572 ms | 328 ms |
| Overload 60 events/s for 60 s: Kafka, 2 workers | 17.0 /s | 33.2 /s | +96 % | 66.9 s | 18.9 s |
| Overload 60 events/s for 60 s: HTTP, 2 API processes | 18.1 /s | 34.5 /s | +90 % | 5,054 ms | 2,652 ms |


The *calibration* tables are back-to-back pairs measured minutes apart on a host that was
partly swapping, so the before/after comparisons hold but their absolute speeds do not.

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
- **The index finding (2026-12-12)**: the second full pass, the first with host recording on every
  row, was 14 to 42 % slower than the first under saturation, with Postgres at twice the CPU per
  event. That led to the missing index (finding 4).
- **Full run after the fix, first try**: the laptop was running on battery, which throttles the
  CPU, and throughput came out 2 to 3 times lower. It was discarded and repeated on charger power.
- **Failure scenarios, first run**: F4 stopped with a timeout in my own lag check (it called the
  admin API, which timed out); the check now asks the broker for committed offsets directly. F5
  also sent every cycle instead of the first 1,500 events (a missing `--limit`). Both were fixed and
  the scenarios were run again from the start with host recording on. The first run's folder
  (`failures-20261211T222151Z`) is kept with a note: all its integrity checks passed too, but the
  host was slower then, so its recovery times are not used.
- **Failure scenarios on the indexed database, first try**: F1 stopped because the script assumed a
  container named `industrial-pulse-worker-1`; after recreating the stack the workers are numbered
  differently. The script now picks a running worker, and the five scenarios were run from the start.

## Limits

One laptop: the load generators share CPUs with the system under test, and there is one Kafka
broker (replication factor 1), so "the broker fails" means the whole bus is down. Each
configuration was measured once in the final run; the two 2-worker measurements differ by 30 %, so
gaps smaller than that should not be read as real. Locust clients wait for each answer (closed loop), so under
overload the HTTP path also slows down the senders. That is how a synchronous client behaves,
and the report says so instead of hiding it. The traffic is a replay of simulated C-MAPSS engines,
not real plant traffic. Workers exit when they lose the consumer-group session for longer than the
45 s session timeout and rely on Docker's restart policy; an in-process rejoin would shorten the
broker-failure stall (about 77 s in F2) and is the obvious next improvement.

Windows logged "low virtual memory" warnings on this laptop during the final run (its page file was
smaller than configured). The recorded host load stayed normal, but this is one more reason to read
the capacity numbers as approximate.

## Next steps

1. Let a worker rejoin its consumer group in the same process instead of exiting, to shorten the
   broker-failure stall.
2. Replace the pandas rolling features with a NumPy path (about two thirds of the prediction time).
3. Repeat each configuration several times to put a spread on the capacity numbers.
4. Route the Prometheus alerts to a pager or chat (they are only evaluated today).
