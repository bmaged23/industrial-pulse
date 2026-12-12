"""Turn a Task 4 run folder into Markdown tables and one figure (nothing is typed by hand).

    uv run python tests/load/summarize_results.py results/streaming/load-<UTC> \
        --failures results/streaming/failures-<UTC> \
        --figure docs/images/charts/streaming_load_test.png

Tables go to stdout. The figure is saved with a CSV of the plotted values next to it.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

PERF_RUNS = [
    ("kafka_burst_1w", "Kafka, 1 worker, burst of 2,000"),
    ("kafka_burst_2w", "Kafka, 2 workers, burst of 2,000"),
    ("kafka_burst_4w", "Kafka, 4 workers, burst of 2,000"),
    ("sync_closed_50", "HTTP, 2 API processes, 50 clients, closed loop"),
    ("kafka_steady_15", "Steady 15 events/s: Kafka, 2 workers"),
    ("sync_steady_15", "Steady 15 events/s: HTTP, 2 API processes"),
    ("kafka_over_60", "Overload 60 events/s for 60 s: Kafka, 2 workers"),
    ("sync_over_60", "Overload 60 events/s for 60 s: HTTP, 2 API processes"),
]
FAILURE_RUNS = [
    ("f1_worker_kill", "F1 one of 2 workers killed (SIGKILL), restarted 20 s later"),
    ("f2_broker_kill", "F2 Kafka broker killed (SIGKILL), restarted 10 s later"),
    ("f3_db_outage_kafka", "F3 Postgres stopped for about 40 s: Kafka path"),
    ("f3_db_outage_sync", "F3 Postgres stopped for about 40 s: HTTP path"),
]


def load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def cpu_by_container(run: Path, label: str) -> dict[str, int]:
    """Mean CPU % of each busy container inside the measured window (Docker's % of one core)."""
    window = load(run / f"window_{label}.json")
    samples: dict[str, list[float]] = defaultdict(list)
    for row in csv.reader((run / f"cpu_{label}.csv").open()):
        if len(row) < 3 or not row[0].isdigit():
            continue
        t, name, pct = int(row[0]), row[1].removeprefix("industrial-pulse-"), row[2].rstrip("%")
        if window["t0"] <= t <= window["t1"] and not name.startswith("replay"):
            samples[name].append(float(pct or 0))
    longest = max((len(v) for v in samples.values()), default=0)
    # a container seen only at the very edge of the window (the next step starting new workers)
    # has too few samples to mean anything
    means = {k: round(statistics.fmean(v)) for k, v in samples.items() if len(v) >= longest / 2}
    return {k: v for k, v in sorted(means.items()) if v > 8}


def perf_rows(run: Path) -> list[dict[str, Any]]:
    rows = []
    for label, title in PERF_RUNS:
        path = run / f"{label}.json"
        if not path.exists():
            continue
        d = load(path)
        db = d["db"]
        lat = db["latency_ms"]
        sent = d.get("producer", {}).get("events_sent")
        rows.append(
            {
                "label": label,
                "run": title,
                "stored": db["n"],
                "sent": sent,
                "throughput": db["throughput_eps"],
                "p50": lat["p50"],
                "p95": lat["p95"],
                "p99": lat["p99"],
                "drain": db["drain_after_last_send_s"],
                "backlog": db["max_backlog_events"],
                "cpu": cpu_by_container(run, label),
            }
        )
    return rows


def ms(v: float) -> str:
    return f"{v / 1000:.1f} s" if v >= 10_000 else f"{v:,.0f} ms"


def perf_markdown(rows: list[dict[str, Any]]) -> str:
    out = [
        "| Run | Stored | Throughput | Latency p50 | p95 | p99 | Drain after last send "
        "| CPU (% of one core) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        names = {"postgres-1": "postgres", "api-1": "api"}
        cpu = ", ".join(f"{names.get(k, k)} {v}" for k, v in r["cpu"].items() if k != "kafka-1")
        out.append(
            f"| {r['run']} | {r['stored']:,} | {r['throughput']:.1f} /s | {ms(r['p50'])} | "
            f"{ms(r['p95'])} | {ms(r['p99'])} | {r['drain']:.0f} s | {cpu} |"
        )
    return "\n".join(out)


def failure_markdown(fail: Path) -> str:
    out = [
        "| Scenario | Sent | Stored | Lost | Stored twice | Engines with gaps | Max latency "
        "| Drain after last send |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, title in FAILURE_RUNS:
        path = fail / f"{label}.json"
        if not path.exists():
            continue
        d = load(path)
        db = d["db"]
        integ = fail / (
            {"f1_worker_kill": "f1_integrity", "f2_broker_kill": "f2_integrity"}.get(
                label, "f3_integrity_kafka"
            )
            + ".json"
        )
        if label.endswith("sync"):
            out.append(
                f"| {title} | n/a | {db['n']} | n/a | n/a | n/a | {ms(db['latency_ms']['max'])} | "
                f"{db['drain_after_last_send_s']:.0f} s |"
            )
            continue
        i = load(integ)
        out.append(
            f"| {title} | {i['sent']:,} | {i['distinct_events']:,} | {i['lost']} | "
            f"{i['stored_twice']} | {i['engines_with_gaps']} | {ms(db['latency_ms']['max'])} | "
            f"{db['drain_after_last_send_s']:.0f} s |"
        )
    return "\n".join(out)


def replicate_markdown(
    later: list[dict[str, Any]],
    earlier: list[dict[str, Any]],
    earlier_name: str = "first run",
    later_name: str = "final run",
) -> str:
    """The same configurations measured twice, side by side."""
    before = {r["label"]: r for r in earlier}
    out = [
        f"| Run | Throughput, {earlier_name} | Throughput, {later_name} | Difference | "
        f"p50, {earlier_name} | p50, {later_name} |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in later:
        e = before.get(r["label"])
        if e is None:
            continue
        diff = 100 * (r["throughput"] - e["throughput"]) / e["throughput"]
        out.append(
            f"| {r['run']} | {e['throughput']:.1f} /s | {r['throughput']:.1f} /s | {diff:+.0f} % | "
            f"{ms(e['p50'])} | {ms(r['p50'])} |"
        )
    return "\n".join(out)


def host_markdown(run: Path) -> str:
    """What else was running on the laptop (samples every ~12 s while the script ran)."""
    path = run / "host_activity.csv"
    if not path.exists():
        return "(no host activity recorded)"
    loads, win, busiest = [], [], defaultdict(float)
    for row in csv.DictReader(path.open()):
        try:
            loads.append(float(row["ubuntu_load1"]))
            if row["windows_cpu_pct"]:
                win.append(float(row["windows_cpu_pct"]))
            m = re.match(r"([\d.]+)%:(.+)", row["busiest_ubuntu_process"])
            if m:
                busiest[m.group(2)] = max(busiest[m.group(2)], float(m.group(1)))
        except (KeyError, ValueError):
            continue
    top = ", ".join(f"{k} {v:.0f} %" for k, v in sorted(busiest.items(), key=lambda kv: -kv[1])[:5])
    return (
        f"{len(loads)} samples: Ubuntu load (1 min) median {statistics.median(loads):.1f}, "
        f"max {max(loads):.1f}; Windows CPU median {statistics.median(win):.0f} %, "
        f"max {max(win):.0f} %; "
        f"busiest Ubuntu processes (peak % of one core): {top}"
    )


def figure(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    from industrial_pulse.evaluation import plotting as P

    by = {r["label"]: r for r in rows}
    kafka, http = P.SERIES[0], P.SERIES[1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))

    ax = axes[0]
    names = ["Kafka\n1 worker", "Kafka\n2 workers", "Kafka\n4 workers", "HTTP\n2 API processes"]
    keys = ["kafka_burst_1w", "kafka_burst_2w", "kafka_burst_4w", "sync_closed_50"]
    vals = [by[k]["throughput"] for k in keys]
    bars = ax.bar(names, vals, color=[kafka, kafka, kafka, http], width=0.62)
    for b, v in zip(bars, vals, strict=True):
        ax.annotate(
            f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", color=P.INK
        )
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_title("Capacity: events stored per second", loc="left")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    pct = ["p50", "p95", "p99"]
    width = 0.36
    for j, (key, color, name) in enumerate(
        [("kafka_steady_15", kafka, "Kafka"), ("sync_steady_15", http, "HTTP")]
    ):
        xs = [i + (j - 0.5) * width for i in range(3)]
        v = [by[key][p] for p in pct]
        bars = ax.bar(xs, v, width=width * 0.92, color=color, label=name)
        for b, val in zip(bars, v, strict=True):
            ax.annotate(
                f"{val:,.0f}",
                (b.get_x() + b.get_width() / 2, val),
                ha="center",
                va="bottom",
                fontsize=8,
                color=P.INK,
            )
    ax.set_xticks(range(3), pct)
    ax.set_title("Steady 15 events/s: latency (ms)", loc="left")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)

    ax = axes[2]
    offered = 3600
    vals = [by["kafka_over_60"]["stored"], by["sync_over_60"]["stored"]]
    bars = ax.bar(["Kafka", "HTTP"], vals, color=[kafka, http], width=0.5)
    for b, v in zip(bars, vals, strict=True):
        ax.annotate(
            f"{v:,}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", color=P.INK
        )
    ax.axhline(offered, color=P.INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(
        1.48, offered + 50, "offered: 3,600", color=P.INK_2, fontsize=8, ha="right", va="bottom"
    )
    ax.set_title("Overload (60/s for 60 s): events accepted", loc="left")
    ax.set_ylim(0, offered * 1.12)
    ax.grid(axis="x", visible=False)

    table = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "cpu"} for r in rows],
    )
    P.save(fig, path, table)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run", type=Path, help="results/streaming/load-<UTC> folder")
    ap.add_argument("--failures", type=Path, help="results/streaming/failures-<UTC> folder")
    ap.add_argument("--replicate", type=Path, help="an earlier task4-<UTC> folder to compare with")
    ap.add_argument("--after", type=Path, help="a later folder (after a fix) to compare with")
    ap.add_argument(
        "--figure", type=Path, help="where to write the PNG (needs the plotting extras)"
    )
    args = ap.parse_args()
    rows = perf_rows(args.run)
    print("### Performance\n")
    print(perf_markdown(rows))
    print("\n### Host activity during the performance runs\n")
    print(host_markdown(args.run))
    if args.replicate:
        print("\n### Replicate\n")
        print(replicate_markdown(rows, perf_rows(args.replicate)))
    if args.after:
        print("\n### After the fix\n")
        print(
            replicate_markdown(
                perf_rows(args.after), rows, "final pass, before the fix", "after the fix"
            )
        )
    if args.failures:
        print("\n### Failure scenarios\n")
        print(failure_markdown(args.failures))
        print("\n### Host activity during the failure scenarios\n")
        print(host_markdown(args.failures))
    if args.figure:
        figure(rows, args.figure)
        print(f"\nfigure: {args.figure}")


if __name__ == "__main__":
    main()
