"""Parse and validate the original C-MAPSS text files and compute RUL labels.

Sensor names stay as IDs (sensor_01..sensor_21); physical quantities are documented in
docs/cards/data-card.md only where the dataset documentation supports them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i:02d}" for i in range(1, 22)]
RAW_COLS = ["unit_id", "cycle", *SETTING_COLS, *SENSOR_COLS]
KEY_COLS = ["engine_key", "subset", "partition", "unit_id", "cycle"]

# Engine counts asserted after parsing. The archive readme (and the project spec) list FD004 as
# 248 train / 249 test, but the published files contain 249 train / 248 test trajectories
# (verified on the MD5-checked archive, RUL_FD004.txt has 248 rows). We assert the actual files.
EXPECTED_ENGINES = {
    "FD001": {"train": 100, "test": 100},
    "FD002": {"train": 260, "test": 259},
    "FD003": {"train": 100, "test": 100},
    "FD004": {"train": 249, "test": 248},
}


class DataValidationError(ValueError):
    pass


def engine_key(subset: str, partition: str, unit_id: int) -> str:
    return f"{subset}/{partition}/{int(unit_id):03d}"


def parse_table(path: Path) -> pd.DataFrame:
    """Read a whitespace-separated file, dropping only empty trailing parser columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    while df.shape[1] > 26 and df.iloc[:, -1].isna().all():
        df = df.iloc[:, :-1]
    if df.shape[1] != 26:
        raise DataValidationError(f"{path.name}: expected 26 columns, found {df.shape[1]}")
    df.columns = RAW_COLS
    return df


def validate_trajectories(df: pd.DataFrame, name: str) -> dict:
    """Validate types, uniqueness, finiteness and monotonic cycles; record gaps, never fill."""
    for col in ("unit_id", "cycle"):
        vals = df[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)) or not np.all(vals == np.round(vals)):
            raise DataValidationError(f"{name}: non-integer values in {col}")
    numeric = df[SETTING_COLS + SENSOR_COLS].to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric)):
        raise DataValidationError(f"{name}: non-finite sensor/setting values")
    if df.duplicated(["unit_id", "cycle"]).any():
        raise DataValidationError(f"{name}: duplicate (unit_id, cycle) rows")
    gaps = {}
    for uid, grp in df.groupby("unit_id", sort=False):
        cyc = grp["cycle"].to_numpy()
        if np.any(np.diff(cyc) <= 0):
            raise DataValidationError(f"{name}: cycles not strictly increasing for unit {uid}")
        if cyc[0] != 1 or np.any(np.diff(cyc) != 1):
            gaps[int(str(uid))] = int((cyc[-1] - cyc[0] + 1) - len(cyc))
    return {"rows": len(df), "engines": int(df["unit_id"].nunique()), "cycle_gaps": gaps}


@dataclass
class SubsetData:
    subset: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_terminal_rul: pd.Series  # indexed by engine_key
    report: dict


def _add_keys(df: pd.DataFrame, subset: str, partition: str) -> pd.DataFrame:
    df = df.astype({"unit_id": int, "cycle": int})
    df.insert(0, "partition", partition)
    df.insert(0, "subset", subset)
    df.insert(0, "engine_key", [engine_key(subset, partition, u) for u in df["unit_id"]])
    return df


def add_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Training RUL at cycle t = final (failure) cycle of the engine minus t."""
    out = df.copy()
    last = out.groupby("engine_key")["cycle"].transform("max")
    out["rul"] = (last - out["cycle"]).astype(int)
    return out


def add_test_rul(df: pd.DataFrame, terminal: pd.Series) -> pd.DataFrame:
    """Retrospective test RUL = terminal RUL + (last observed cycle - t). Evaluation only."""
    out = df.copy()
    last = out.groupby("engine_key")["cycle"].transform("max")
    out["rul"] = (out["engine_key"].map(terminal) + (last - out["cycle"])).astype(int)
    return out


def load_subset(raw_dir: Path, subset: str, check_counts: bool = True) -> SubsetData:
    raw_dir = Path(raw_dir)
    train_raw = parse_table(raw_dir / f"train_{subset}.txt")
    test_raw = parse_table(raw_dir / f"test_{subset}.txt")
    rul_raw = pd.read_csv(raw_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None)
    rul_raw = rul_raw.dropna(axis=1, how="all")
    if rul_raw.shape[1] != 1:
        raise DataValidationError(f"RUL_{subset}.txt: expected one column")

    rep_train = validate_trajectories(train_raw, f"train_{subset}")
    rep_test = validate_trajectories(test_raw, f"test_{subset}")

    test_units = sorted(test_raw["unit_id"].astype(int).unique())
    if len(rul_raw) != len(test_units):
        raise DataValidationError(
            f"{subset}: {len(rul_raw)} RUL rows but {len(test_units)} test engines"
        )
    if test_units != list(range(1, len(test_units) + 1)):
        raise DataValidationError(f"{subset}: test unit ids are not 1..N")
    terminal = pd.Series(
        rul_raw.iloc[:, 0].astype(int).to_numpy(),
        index=[engine_key(subset, "test", u) for u in test_units],
        name="terminal_rul",
    )
    if (terminal < 0).any():
        raise DataValidationError(f"{subset}: negative terminal RUL")

    if check_counts:
        exp = EXPECTED_ENGINES[subset]
        if rep_train["engines"] != exp["train"] or rep_test["engines"] != exp["test"]:
            raise DataValidationError(
                f"{subset}: engine counts train={rep_train['engines']} test={rep_test['engines']} "
                f"differ from expected {exp}"
            )

    train = add_train_rul(_add_keys(train_raw, subset, "train"))
    test = add_test_rul(_add_keys(test_raw, subset, "test"), terminal)
    report = {"subset": subset, "train": rep_train, "test": rep_test}
    return SubsetData(subset, train, test, terminal, report)


def terminal_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Last observed row per engine (the official evaluation endpoint for test data)."""
    idx = df.groupby("engine_key")["cycle"].idxmax()
    return df.loc[idx].sort_values("engine_key").reset_index(drop=True)
