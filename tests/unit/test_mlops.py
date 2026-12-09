"""Task 5 unit tests on SYNTHETIC data (never benchmark results)."""

import numpy as np
import pandas as pd
import pytest

from industrial_pulse.data.cmapss import SENSOR_COLS, SETTING_COLS, _add_keys, add_train_rul
from industrial_pulse.data.splits import LeakageError
from industrial_pulse.mlops.gates import GateConfig, evaluate_gates, relative_change
from industrial_pulse.mlops.lifecycle import bootstrap_rmse_gain
from industrial_pulse.mlops.simulation import (
    build_stream,
    performance_trigger_sequence,
    trigger_sequence,
    validate_training_pool,
)
from industrial_pulse.monitoring.drift import DriftConfig, DriftMonitor, benjamini_hochberg, psi
from tests.fixtures.synthetic import synthetic_raw


# --------------------------------------------------------------------------- gates
def _m(rmse, nasa=10.0, recall=0.9):
    return {"rmse": rmse, "nasa_score_per_engine": nasa, "recall": recall}


RES_OK = {
    "latency_p95_ms": 5.0,
    "latency_median_ms": 4.0,
    "champion_latency_median_ms": 4.0,
    "model_mb": 1.0,
    "train_seconds": 10.0,
}


def test_gates_pass_when_candidate_is_better_on_new_and_not_worse_on_old():
    champ = {"old": _m(20.0), "new": _m(40.0)}
    cand = {"old": _m(20.5), "new": _m(30.0)}
    d = evaluate_gates(champ, cand, RES_OK, GateConfig(), smoke_ok=True)
    assert d["promote"] and d["failed_gates"] == []
    assert d["values"]["new_domain_rmse_gain"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("cand", "gate"),
    [
        ({"old": _m(20.0), "new": _m(39.5)}, "new_domain_rmse_gain"),  # 1.25% < 2%
        ({"old": _m(21.5), "new": _m(30.0)}, "old_domain_rmse_loss"),  # +7.5% > 5%
        ({"old": _m(20.0, nasa=12.0), "new": _m(30.0)}, "nasa_old"),
        ({"old": _m(20.0), "new": _m(30.0, nasa=12.0)}, "nasa_new"),
        ({"old": _m(20.0, recall=0.85), "new": _m(30.0)}, "recall_old"),
        ({"old": _m(20.0), "new": _m(30.0, recall=0.85)}, "recall_new"),
    ],
)
def test_each_gate_can_reject(cand, gate):
    champ = {"old": _m(20.0), "new": _m(40.0)}
    d = evaluate_gates(champ, cand, RES_OK, GateConfig(), smoke_ok=True)
    assert not d["promote"] and gate in d["failed_gates"]


def test_resource_and_smoke_gates_and_nonfinite_inputs_fail_closed():
    champ = {"old": _m(20.0), "new": _m(40.0)}
    cand = {"old": _m(20.0), "new": _m(30.0)}
    slow = {**RES_OK, "latency_median_ms": 8.0}  # 2x the champion, budget is 1.5x
    assert "latency" in evaluate_gates(champ, cand, slow, GateConfig(), True)["failed_gates"]
    ceiling = {**RES_OK, "latency_p95_ms": 5000.0}
    assert "latency" in evaluate_gates(champ, cand, ceiling, GateConfig(), True)["failed_gates"]
    noisy_machine = {**RES_OK, "latency_median_ms": 120.0, "champion_latency_median_ms": 100.0}
    assert evaluate_gates(champ, cand, noisy_machine, GateConfig(), True)["promote"]
    assert (
        "schema_and_smoke"
        in evaluate_gates(champ, cand, RES_OK, GateConfig(), False)["failed_gates"]
    )
    nan = {"old": _m(float("nan")), "new": _m(30.0)}
    res = evaluate_gates(champ, nan, RES_OK, GateConfig(), True)
    assert not res["promote"] and "old_domain_rmse_loss" in res["failed_gates"]
    assert np.isnan(relative_change(1.0, 0.0))


# --------------------------------------------------------------------------- drift statistics
def test_psi_is_near_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.02
    assert psi(ref, rng.normal(1.5, 1, 2000)) > 0.5
    assert psi(np.ones(100), np.ones(50)) == pytest.approx(0.0, abs=1e-9)  # constant reference


def test_benjamini_hochberg_matches_hand_computation():
    adj = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.20]))
    np.testing.assert_allclose(adj, [0.04, 0.0533333, 0.0533333, 0.2], atol=1e-6)


def _batch(n_eng, shift, seed):
    df = _add_keys(synthetic_raw(n_eng, seed=seed, min_life=60, max_life=90), "FD001", "train")
    cols = [c for c in SENSOR_COLS if c not in ("sensor_01", "sensor_05")]
    df[cols] = df[cols] + shift
    return df


def test_drift_monitor_triggers_after_consecutive_eligible_shifted_batches():
    ref = _batch(30, 0.0, 1)
    mon = DriftMonitor(DriftConfig(min_rows=100, min_engines=3, consecutive=2)).fit(ref)
    assert "sensor_01" not in mon.features_  # constant sensors are not monitored
    same = mon.evaluate(_batch(8, 0.0, 2))
    assert same["eligible"] and not same["triggered"] and same["drift_share"] < 0.2
    first = mon.evaluate(_batch(8, 5.0, 3))
    assert first["drift_share"] >= 0.2 and not first["triggered"] and first["streak"] == 1
    second = mon.evaluate(_batch(8, 5.0, 4))
    assert second["triggered"] and second["streak"] == 2
    small = mon.evaluate(_batch(2, 5.0, 5))  # too few engines: ineligible, no state change
    assert not small["eligible"] and small["streak"] == 2


def test_trigger_sequences():
    hi = pd.Series([0.5, 0.5, 0.0, 0.0])
    lo = pd.Series([0.0, 0.0, 0.0, 0.0])
    # an ineligible batch (None) neither triggers nor resets the streak of eligible batches
    got = trigger_sequence([lo, hi, hi, None, hi], 0.2, 0.4, 2)
    assert got == [False, False, True, False, True]
    assert trigger_sequence([hi, lo, hi], 0.2, 0.4, 2) == [False, False, False]  # lo resets
    assert performance_trigger_sequence([None, 2.0, 2.0, 1.0, 2.0], 1.5, 2) == [
        False,
        False,
        True,
        False,
        False,
    ]


# --------------------------------------------------------------------------- bootstrap
def test_bootstrap_rmse_gain_sign_and_pairing():
    rng = np.random.default_rng(0)
    rows = [
        (f"e{i}", c, 50.0 - c, 50.0 - c + rng.normal(0, 10)) for i in range(20) for c in range(5)
    ]
    a = pd.DataFrame(rows, columns=["engine_key", "cycle", "rul", "rul_pred"])
    b = a.assign(rul_pred=a["rul"] + (a["rul_pred"] - a["rul"]) * 0.5)  # half the error
    res = bootstrap_rmse_gain(a, b, n_boot=300, seed=1)
    assert res["gain"] == pytest.approx(0.5, abs=1e-9) and res["ci_low"] > 0.4
    with pytest.raises(ValueError):
        bootstrap_rmse_gain(a, b[b["engine_key"] != "e0"])


# --------------------------------------------------------------------------- streams
def _split(n_old=40, n_new=70):
    def keys(subset, n, part, start):
        return [f"{subset}/train/{i:03d}" for i in range(start, start + n)]

    eng = {
        "train": keys("FD001", n_old, "t", 1) + keys("FD002", n_new, "t", 1),
        "validation": keys("FD001", 6, "v", 101) + keys("FD002", 8, "v", 101),
        "holdout": keys("FD001", 6, "h", 201) + keys("FD002", 8, "h", 201),
    }
    return {"split_id": "split-test", "engines": eng}


STREAM_CFG = {
    "old_subset": "FD001",
    "new_subset": "FD002",
    "batch_size": 5,
    "n_initial": 20,
    "prefix_batches": 2,
    "shifted_batches": 6,
    "label_delay_batches": 1,
}


def test_stream_is_reproducible_disjoint_and_orders_domains():
    split = _split()
    a, b = (
        build_stream("shifted", split, STREAM_CFG, 7),
        build_stream("shifted", split, STREAM_CFG, 7),
    )
    assert a.batches == b.batches and a.initial == b.initial
    assert build_stream("shifted", split, STREAM_CFG, 8).batches != a.batches
    assert a.onset == 2 and a.batch_domain == ["old"] * 2 + ["new"] * 6
    assert all(e.startswith("FD001/") for e in a.batches[0] + a.batches[1])
    assert all(e.startswith("FD002/") for e in a.batches[2] + a.batches[7])
    used = set(a.initial) | set(a.arrival_engines())
    assert not used & (set(a.gate["old"]) | set(a.gate["new"]))
    assert not used & (set(a.evaluation["old"]) | set(a.evaluation["new"]))
    ctrl = build_stream("control", split, STREAM_CFG, 7)
    assert ctrl.onset is None and set(ctrl.batch_domain) == {"same"}
    assert ctrl.gate["old"] == ctrl.gate["new"] and len(ctrl.batches) == 8


def test_stream_rejects_insufficient_engines():
    with pytest.raises(ValueError):
        build_stream("shifted", _split(n_old=24), STREAM_CFG, 1)


def test_training_pool_validation_catches_leakage_and_bad_values():
    df = add_train_rul(_add_keys(synthetic_raw(4, seed=3), "FD001", "train"))
    assert validate_training_pool(df, set()) == []
    keys = sorted(df["engine_key"].unique())
    assert "gate/evaluation engines" in validate_training_pool(df, {keys[0]})[0]
    bad = df.copy()
    bad.loc[0, SENSOR_COLS[3]] = np.nan
    assert "non-finite" in validate_training_pool(bad, set())[0]
    test_rows = df.assign(partition="test")
    assert any("official test" in p for p in validate_training_pool(test_rows, set()))
    assert validate_training_pool(df.iloc[0:0], set()) == ["empty training pool"]
    assert "missing columns" in validate_training_pool(df.drop(columns=["rul"]), set())[0]
    with pytest.raises(LeakageError):
        from industrial_pulse.data.splits import assert_disjoint

        assert_disjoint({"a": ["x"], "b": ["x"]})
    assert SETTING_COLS  # imported constants are used by the pool validator
