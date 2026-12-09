"""Identical input traces for the sync (HTTP) and async (Kafka) benchmark paths.

A virtual fleet reuses the real C-MAPSS trajectories cyclically under unique engine keys
(`FDxxx/sim<N>/<NNN>`; at most 999 engines per namespace), so 10 / 100 / 1,000 / 10,000 virtual
engines all replay genuine sensor behaviour. Events carry no labels.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd

from industrial_pulse.streaming.events import stable_event_id

PER_NAMESPACE = 999


def virtual_engine_events(
    frame: pd.DataFrame, n_engines: int, run_tag: str, ns_base: int = 1
) -> list[list[dict[str, Any]]]:
    """One ordered event list per virtual engine. `run_tag` makes event ids unique per run."""
    real = sorted(frame["engine_key"].unique())
    if not real:
        raise ValueError("empty trace frame")
    by_key = {k: g.sort_values("cycle") for k, g in frame.groupby("engine_key", sort=True)}
    out: list[list[dict[str, Any]]] = []
    for i in range(n_engines):
        src = by_key[real[i % len(real)]]
        ns, num = ns_base + i // PER_NAMESPACE, i % PER_NAMESPACE + 1
        if ns > 9999:
            raise ValueError("at most 9,999 namespaces x 999 engines are addressable")
        subset = str(src["subset"].iloc[0])
        key = f"{subset}/sim{ns}/{num:03d}"
        out.append(
            [
                {
                    "schema_version": "1",
                    "event_id": stable_event_id(run_tag, key, int(r.cycle)),
                    "engine_key": key,
                    "subset": subset,
                    "cycle": int(r.cycle),
                    "settings": [float(r.setting_1), float(r.setting_2), float(r.setting_3)],
                    "sensors": [float(getattr(r, f"sensor_{j:02d}")) for j in range(1, 22)],
                }
                for r in src.itertuples(index=False)
            ]
        )
    return out


def stamp(event: dict[str, Any]) -> dict[str, Any]:
    """Copy with `event_time` set to now (call right before sending)."""
    return {**event, "event_time": datetime.now(UTC).isoformat()}


def interleave(per_engine: list[list[dict[str, Any]]]):
    """Round-robin by cycle across engines (what the Kafka replay generator emits)."""
    longest = max((len(e) for e in per_engine), default=0)
    for pos in range(longest):
        for events in per_engine:
            if pos < len(events):
                yield events[pos]
