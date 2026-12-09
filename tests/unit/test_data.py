import zipfile

import numpy as np
import pandas as pd
import pytest

from industrial_pulse.data.acquire import DataAcquisitionError, safe_extract, verify_archive
from industrial_pulse.data.cmapss import (
    DataValidationError,
    add_test_rul,
    parse_table,
    terminal_rows,
    validate_trajectories,
)
from industrial_pulse.data.splits import LeakageError, assert_disjoint, make_split
from tests.fixtures.synthetic import synthetic_frame, synthetic_raw, write_raw_txt


def test_parse_drops_trailing_empty_columns(tmp_path):
    raw = synthetic_raw(2)
    path = tmp_path / "train_FD001.txt"
    write_raw_txt(raw, path)
    df = parse_table(path)
    assert df.shape == raw.shape
    assert list(df.columns)[:2] == ["unit_id", "cycle"]


def test_parse_rejects_wrong_column_count(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("1 1 0.1 0.2\n1 2 0.1 0.2\n")
    with pytest.raises(DataValidationError):
        parse_table(path)


def test_validation_rejects_duplicates_and_nonfinite():
    raw = synthetic_raw(2)
    dup = pd.concat([raw, raw.iloc[[0]]])
    with pytest.raises(DataValidationError):
        validate_trajectories(dup, "dup")
    bad = raw.copy()
    bad.loc[3, "sensor_05"] = np.inf
    with pytest.raises(DataValidationError):
        validate_trajectories(bad, "inf")


def test_validation_records_gaps_not_fills():
    raw = synthetic_raw(1)
    gapped = raw[raw["cycle"] != 5]
    rep = validate_trajectories(gapped, "gap")
    assert rep["cycle_gaps"] == {1: 1}


def test_train_rul_arithmetic():
    df = synthetic_frame(3)
    for _, g in df.groupby("engine_key"):
        last = g["cycle"].max()
        assert (g["rul"] == last - g["cycle"]).all()
        assert g["rul"].min() == 0


def test_test_rul_retrospective_arithmetic():
    df = synthetic_frame(2).drop(columns="rul").assign(partition="test")
    df["engine_key"] = df["engine_key"].str.replace("/train/", "/test/")
    terminal = pd.Series({k: 10 + i for i, k in enumerate(sorted(df["engine_key"].unique()))})
    out = add_test_rul(df, terminal)
    ends = terminal_rows(out)
    assert ends["rul"].tolist() == terminal.sort_index().tolist()
    g = out[out["engine_key"] == terminal.index[0]]
    assert g["rul"].iloc[0] == 10 + g["cycle"].max() - g["cycle"].iloc[0]


def test_split_disjoint_stratified_and_deterministic():
    keys = {
        "FD001": [f"FD001/train/{i:03d}" for i in range(1, 101)],
        "FD002": [f"FD002/train/{i:03d}" for i in range(1, 261)],
    }
    a = make_split(keys, seed=42)
    b = make_split(keys, seed=42)
    assert a["engines"] == b["engines"] and a["split_id"] == b["split_id"]
    assert sum(a["counts"].values()) == 360
    fd1_train = [k for k in a["engines"]["train"] if k.startswith("FD001")]
    assert len(fd1_train) == 70
    assert make_split(keys, seed=1)["split_id"] != a["split_id"]


def test_assert_disjoint_detects_leakage():
    with pytest.raises(LeakageError):
        assert_disjoint({"train": ["a", "b"], "validation": ["b"]})
    with pytest.raises(LeakageError):
        assert_disjoint({"train": ["FD001/test/001"]})


def test_safe_extract_rejects_traversal(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../../etc/train_FD001.txt", "x")
    with pytest.raises(DataAcquisitionError):
        safe_extract(z, tmp_path / "out", members=("train_FD001.txt",))


def test_safe_extract_missing_member(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("CMAPSSData/readme.txt", "x")
    with pytest.raises(DataAcquisitionError, match="missing"):
        safe_extract(z, tmp_path / "out", members=("train_FD001.txt",))


def test_verify_archive_md5_mismatch(tmp_path):
    f = tmp_path / "CMAPSSData.zip"
    f.write_bytes(b"not the archive")
    with pytest.raises(DataAcquisitionError, match="MD5"):
        verify_archive(f)
