"""Prepare processed C-MAPSS tables, split manifests and a short EDA summary."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from industrial_pulse.config import check_subsets
from industrial_pulse.data.cmapss import SENSOR_COLS, load_subset
from industrial_pulse.data.splits import make_split, save_split
from industrial_pulse.utils.runinfo import file_hash, utc_now, write_json


def processed_path(processed_dir: Path, subset: str, partition: str) -> Path:
    return Path(processed_dir) / f"{subset}_{partition}.parquet"


def prepare(cfg: dict, data_root: Path) -> dict:
    subsets = check_subsets(cfg.get("subsets", ["FD001"]))
    raw_dir = data_root / "raw" / "CMAPSSData"
    processed = data_root / "processed"
    manifests = data_root / "manifests"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"{raw_dir} missing. Run `industrial-pulse data fetch` first.")
    processed.mkdir(parents=True, exist_ok=True)

    reports, keys, outputs, eda = {}, {}, {}, {}
    for subset in subsets:
        sd = load_subset(raw_dir, subset)
        reports[subset] = sd.report
        for part, df in (("train", sd.train), ("test", sd.test)):
            path = processed_path(processed, subset, part)
            df.to_parquet(path, index=False)
            outputs[path.name] = file_hash(path)
        keys[subset] = sorted(sd.train["engine_key"].unique())
        life = sd.train.groupby("engine_key")["cycle"].max()
        std = sd.train[SENSOR_COLS].std(ddof=0)
        eda[subset] = {
            "train_rows": len(sd.train),
            "test_rows": len(sd.test),
            "train_lifetime_cycles": life.describe().round(2).to_dict(),
            "test_observed_cycles": sd.test.groupby("engine_key")["cycle"]
            .max()
            .describe()
            .round(2)
            .to_dict(),
            "test_terminal_rul": sd.test_terminal_rul.describe().round(2).to_dict(),
            "near_constant_sensors_train": [s for s in SENSOR_COLS if std[s] < 1e-6],
            "distinct_setting_triplets_train": int(
                sd.train[["setting_1", "setting_2", "setting_3"]]
                .round(0)
                .drop_duplicates()
                .shape[0]
            ),
        }

    split_cfg = cfg.get("split", {})
    seed = int(split_cfg.get("seed", 42))
    fractions = tuple(split_cfg.get("fractions", (0.70, 0.15, 0.15)))
    split = make_split(keys, fractions=fractions, seed=seed)
    split_name = cfg.get("split_name", f"split_{'-'.join(subsets)}_seed{seed}.json")
    save_split(split, manifests / split_name)

    summary = {
        "created_at": utc_now(),
        "subsets": subsets,
        "validation": reports,
        "processed_files_sha256": outputs,
        "split_file": f"manifests/{split_name}",
        "split_id": split["split_id"],
        "split_counts": split["counts"],
        "eda": eda,
    }
    write_json(manifests / f"prepare_{'-'.join(subsets)}.json", summary)
    return summary


def load_processed(data_root: Path, subsets: list[str], partition: str) -> pd.DataFrame:
    frames = []
    for subset in check_subsets(subsets):
        path = processed_path(data_root / "processed", subset, partition)
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Run `industrial-pulse data prepare`.")
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)
