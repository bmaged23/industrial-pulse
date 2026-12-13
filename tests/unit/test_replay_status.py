from datetime import UTC, datetime, timedelta

from industrial_pulse.api.app import REPLAY_INTERRUPTED, REPLAY_SILENT_S, _replay_view
from industrial_pulse.streaming.kafka_io import run_replay
from industrial_pulse.web.routes import _estimate

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)


def _row(status: str = "running", beat_age: float | None = None, age: float = 3600) -> dict:
    config = {} if beat_age is None else {"heartbeat": NOW.timestamp() - beat_age}
    return {"status": status, "config": config, "created_at": NOW - timedelta(seconds=age)}


def test_a_replay_that_keeps_reporting_is_still_running():
    assert _replay_view(_row(beat_age=5), NOW.timestamp())["status"] == "running"


def test_a_silent_replay_is_shown_as_stopped():
    for row in (_row(beat_age=REPLAY_SILENT_S + 1), _row()):  # with and without a heartbeat
        item = _replay_view(row, NOW.timestamp())
        assert (item["status"], item["note"]) == ("failed", REPLAY_INTERRUPTED)


def test_finished_replays_are_left_alone():
    assert _replay_view(_row(status="done"), NOW.timestamp())["status"] == "done"


def test_sending_reports_progress():
    class Producer:
        def produce(self, *a, **k): ...
        def poll(self, _): ...
        def flush(self, _): ...

    seen: list[int] = []
    events = ({"engine_key": "e", "cycle": i} for i in range(3))
    assert run_replay(Producer(), events, progress=seen.append, every=0) == 3
    assert seen == [1, 2, 3]


def test_training_bar_grows_with_time_but_follows_the_real_stage():
    typical = 360.0
    early, later = _estimate(2, 60, typical), _estimate(2, 200, typical)
    assert early["percent"] < later["percent"] and later["left"] == "about 3 minutes left"
    assert _estimate(1, 500, typical)["percent"] == 12  # cannot run ahead of its stage
    assert _estimate(3, 100, typical)["percent"] == 88  # finished learning early: jumps ahead
    assert _estimate(2, 500, typical)["left"] == "taking a little longer than usual"
