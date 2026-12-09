"""SYNTHETIC test fixtures. Never use these numbers as benchmark results."""

from __future__ import annotations

import numpy as np
import pandas as pd

from industrial_pulse.data.cmapss import RAW_COLS, SENSOR_COLS, SETTING_COLS


def synthetic_raw(n_engines: int = 6, seed: int = 0, min_life: int = 40, max_life: int = 80):
    """Raw 26-column table with a degradation trend in a few sensors."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_engines + 1):
        life = int(rng.integers(min_life, max_life))
        for cycle in range(1, life + 1):
            health = cycle / life
            settings = rng.normal(0, 0.001, 3).tolist()
            sensors = []
            for i in range(21):
                if i in (0, 4):  # constant sensors
                    sensors.append(100.0)
                elif i < 8:
                    sensors.append(10 + i + 3 * health**2 + rng.normal(0, 0.05))
                else:
                    sensors.append(5 + i + rng.normal(0, 0.05))
            rows.append([unit, cycle, *settings, *sensors])
    return pd.DataFrame(rows, columns=RAW_COLS)


def synthetic_frame(n_engines: int = 6, seed: int = 0, subset: str = "FD001") -> pd.DataFrame:
    from industrial_pulse.data.cmapss import _add_keys, add_train_rul

    return add_train_rul(_add_keys(synthetic_raw(n_engines, seed), subset, "train"))


def write_raw_txt(df: pd.DataFrame, path) -> None:
    """Write in the archive's format (space separated with trailing spaces)."""
    with open(path, "w") as fh:
        for row in df.itertuples(index=False):
            vals = [str(int(row[0])), str(int(row[1]))] + [f"{v:.4f}" for v in row[2:]]
            fh.write(" ".join(vals) + "  \n")


__all__ = ["synthetic_raw", "synthetic_frame", "write_raw_txt", "SENSOR_COLS", "SETTING_COLS"]


def synthetic_domain(subset: str, units: list[int], seed: int, shift: float) -> pd.DataFrame:
    """Labelled trajectories for explicit engine numbers; `shift` moves sensors and a setting
    so a second domain differs measurably from the first (SYNTHETIC)."""
    from industrial_pulse.data.cmapss import _add_keys, add_train_rul

    raw = synthetic_raw(len(units), seed=seed, min_life=45, max_life=70)
    raw["unit_id"] = raw["unit_id"].map(dict(zip(range(1, len(units) + 1), units, strict=True)))
    df = add_train_rul(_add_keys(raw, subset, "train"))
    moving = [c for c in SENSOR_COLS if c not in ("sensor_01", "sensor_05")]
    df[moving] = df[moving] + shift
    df[SETTING_COLS[0]] = df[SETTING_COLS[0]] + shift / 10
    return df


def synthetic_world(n_old: int = 36, n_new: int = 50):
    """Two shifted domains with train / validation / holdout engines and a split manifest."""
    ids = lambda a, n: list(range(a, a + n))  # noqa: E731
    old = synthetic_domain("FD001", ids(1, n_old) + ids(101, 4) + ids(201, 4), 1, 0.0)
    new = synthetic_domain("FD002", ids(1, n_new) + ids(101, 6) + ids(201, 6), 2, 4.0)
    key = lambda s, ns: [f"{s}/train/{i:03d}" for i in ns]  # noqa: E731
    split = {
        "split_id": "split-synthetic",
        "engines": {
            "train": key("FD001", ids(1, n_old)) + key("FD002", ids(1, n_new)),
            "validation": key("FD001", ids(101, 4)) + key("FD002", ids(101, 6)),
            "holdout": key("FD001", ids(201, 4)) + key("FD002", ids(201, 6)),
        },
    }
    return pd.concat([old, new], ignore_index=True), split
