import numpy as np

from industrial_pulse.web import ranges


def test_offsets_come_from_past_errors_of_similar_estimates():
    estimates = [20.0] * 100 + [50.0] * 100
    truths = [20.0 + e for e in np.linspace(-10, 10, 100)] + [50.0] * 100
    offsets = ranges.table(estimates, truths)
    assert set(offsets) == {0, 1}  # no healthy cases seen, so no healthy range
    lo, hi = offsets[0]
    assert -9.5 < lo < -8.5 and 7.5 < hi < 8.5  # cautious side: 5th and 90th percentile
    assert offsets[1] == (0.0, 0.0)


def test_range_text():
    offsets = {0: (-8.0, 6.0), 2: (-30.0, 70.0)}
    assert ranges.likely(5.0, offsets) == {
        "low": 0, "high": 11, "text": "Likely between 0 and 11 flights"
    }  # fmt: skip
    assert ranges.likely(100.0, offsets)["text"] == "Likely at least 70 flights"
    assert ranges.likely(50.0, offsets) is None  # nothing measured for this group
