import pandas as pd

from industrial_pulse.streaming.events import SensorEvent
from industrial_pulse.streaming.traces import interleave, stamp, virtual_engine_events
from tests.fixtures.synthetic import synthetic_frame


def test_virtual_fleet_has_unique_valid_keys_beyond_one_namespace():
    frame = synthetic_frame(4, seed=2)
    fleet = virtual_engine_events(frame, 1200, "run-a", ns_base=7)
    keys = [e[0]["engine_key"] for e in fleet]
    assert len(set(keys)) == 1200
    assert (
        keys[0] == "FD001/sim7/001"
        and keys[998] == "FD001/sim7/999"
        and keys[999].endswith("sim8/001")
    )
    ids = {ev["event_id"] for events in fleet[:50] for ev in events}
    assert len(ids) == sum(len(e) for e in fleet[:50])  # event ids unique across engines
    parsed = SensorEvent.model_validate(stamp(fleet[0][0]))  # contract-valid, no label fields
    assert parsed.cycle == 1 and "rul" not in fleet[0][0]


def test_traces_are_identical_for_identical_inputs_and_distinct_per_run_tag():
    frame = synthetic_frame(3, seed=1)
    a = virtual_engine_events(frame, 6, "r1")
    b = virtual_engine_events(frame, 6, "r1")
    c = virtual_engine_events(frame, 6, "r2")
    assert a == b and a[0][0]["event_id"] != c[0][0]["event_id"]
    assert a[0][0]["sensors"] == a[3][0]["sensors"]  # engine 3 reuses real trajectory 0


def test_interleave_is_round_robin_by_cycle():
    frame = synthetic_frame(2, seed=4)
    fleet = virtual_engine_events(frame, 2, "r")
    first = [(e["engine_key"], e["cycle"]) for e in list(interleave(fleet))[:4]]
    assert [c for _, c in first] == [1, 1, 2, 2]
    assert pd.Series([k for k, _ in first]).nunique() == 2
