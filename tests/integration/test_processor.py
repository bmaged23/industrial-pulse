"""Streaming processor on SQLite with a SYNTHETIC release (not a benchmark)."""

from datetime import UTC, datetime

import numpy as np
import pytest
from sqlalchemy import create_engine, func, select

from industrial_pulse.registry.bundle import ModelBundle, current_release, rollback, set_current
from industrial_pulse.storage import schema as t
from industrial_pulse.streaming.events import stable_event_id
from industrial_pulse.streaming.processor import HistoryCache, StreamProcessor


def _event(row, replay="r1"):
    return {
        "event_id": stable_event_id(replay, row["engine_key"], row["cycle"]),
        "engine_key": row["engine_key"],
        "subset": "FD001",
        "cycle": int(row["cycle"]),
        "event_time": datetime.now(UTC).isoformat(),
        "settings": [float(row[f"setting_{i}"]) for i in (1, 2, 3)],
        "sensors": [float(row[f"sensor_{i:02d}"]) for i in range(1, 22)],
    }


def _db():
    eng = create_engine("sqlite+pysqlite:///:memory:")
    t.metadata.create_all(eng)
    return eng


def test_stream_matches_offline_and_is_idempotent(release):
    _, path, df = release
    bundle = ModelBundle.load(path)
    db = _db()
    proc = StreamProcessor(db, bundle)
    key = df["engine_key"].iloc[0]
    eng = df[df["engine_key"] == key].sort_values("cycle")
    online = []
    for _, row in eng.iterrows():
        res = proc.process(proc.parse(_event(row)))
        online.append(res)
    assert online[0].status == "warmup" and online[0].prediction["rul_pred"] is None
    assert online[5].status == "ok"
    offline = bundle.predict_frame(eng)
    on = np.array([r.prediction["rul_pred"] for r in online[2:]], dtype=float)
    np.testing.assert_allclose(on, offline["rul_pred"].to_numpy()[2:], rtol=1e-5, atol=1e-4)
    on_s = np.array([r.prediction["anomaly_score"] for r in online[2:]], dtype=float)
    np.testing.assert_allclose(on_s, offline["anomaly_score"].to_numpy()[2:], rtol=1e-5, atol=1e-6)

    # Duplicate delivery returns the stored prediction and writes nothing new.
    again = proc.process(proc.parse(_event(eng.iloc[10])))
    assert again.status == "duplicate"
    with db.connect() as c:
        n_pred = c.execute(select(func.count()).select_from(t.predictions)).scalar()
        n_read = c.execute(select(func.count()).select_from(t.sensor_readings)).scalar()
    assert n_pred == n_read == len(eng)

    # Alerts were persisted as RUL dropped, with an outbox record each.
    with db.connect() as c:
        alerts = c.execute(select(t.alerts)).mappings().all()
        outbox_alerts = c.execute(
            select(func.count())
            .select_from(t.outbox)
            .where(t.outbox.c.topic == "maintenance.alert.v1")
        ).scalar()
    assert len(alerts) >= 1 and outbox_alerts == len(alerts)


def test_late_event_rejected_and_invalid_parsed(release):
    _, path, df = release
    proc = StreamProcessor(_db(), ModelBundle.load(path))
    eng = df[df["engine_key"] == df["engine_key"].iloc[0]].sort_values("cycle")
    proc.process(proc.parse(_event(eng.iloc[4])))
    late = proc.process(proc.parse(_event(eng.iloc[2], replay="other")))
    assert late.status == "late"
    bad = _event(eng.iloc[5])
    bad["sensors"] = bad["sensors"][:20]
    assert proc.parse(bad).status == "invalid"
    bad2 = _event(eng.iloc[5])
    bad2["rul"] = 3  # truth must not be accepted on inference topics
    assert proc.parse(bad2).status == "invalid"


def test_restart_rebuilds_state_from_db(release):
    _, path, df = release
    bundle = ModelBundle.load(path)
    db = _db()
    eng = df[df["engine_key"] == df["engine_key"].iloc[1]].sort_values("cycle")
    p1 = StreamProcessor(db, bundle)
    for _, row in eng.iloc[:25].iterrows():
        p1.process(p1.parse(_event(row)))
    # "Crash": new processor with an empty cache continues from durable history.
    p2 = StreamProcessor(db, bundle, cache=HistoryCache())
    r_restart = p2.process(p2.parse(_event(eng.iloc[25])))
    db2 = _db()
    p3 = StreamProcessor(db2, bundle)
    for _, row in eng.iloc[:26].iterrows():
        r_continuous = p3.process(p3.parse(_event(row)))
    assert r_restart.prediction["rul_pred"] == pytest.approx(r_continuous.prediction["rul_pred"])


def test_bundle_rejects_tampered_artifact_and_rollback(release, tmp_path):
    root, path, _ = release
    releases = path.parent
    assert current_release(releases) == "release-synthetic-a"
    import shutil

    b_dir = releases / "release-synthetic-b"
    shutil.copytree(path, b_dir)
    import json

    m = json.loads((b_dir / "manifest.json").read_text())
    m["release_id"] = "release-synthetic-b"
    (b_dir / "manifest.json").write_text(json.dumps(m))
    set_current(releases, "release-synthetic-b", "promote")
    assert rollback(releases, "smoke test failed") == "release-synthetic-a"
    (b_dir / "rul_model.pkl").write_bytes(b"tampered")
    with pytest.raises(Exception, match="Checksum"):
        ModelBundle.load(b_dir)


def test_stale_cache_is_detected_and_history_len_is_true_count(release):
    _, path, df = release
    bundle = ModelBundle.load(path)
    eng = df[df["engine_key"] == df["engine_key"].iloc[3]].sort_values("cycle")
    assert len(eng) > bundle.history_needed + 5
    db = _db()
    cache = HistoryCache()
    p1 = StreamProcessor(db, bundle, cache=cache)
    for _, row in eng.iloc[:30].iterrows():
        p1.process(p1.parse(_event(row)))
    key = eng["engine_key"].iloc[0]
    # Simulate a crash after DB commit but before the cache write: cache misses cycle 30.
    cache.put(key, cache.get(key)[:-1])
    res = p1.process(p1.parse(_event(eng.iloc[30])))
    ref_db = _db()
    ref = StreamProcessor(ref_db, bundle)
    for _, row in eng.iloc[:31].iterrows():
        r_ref = ref.process(ref.parse(_event(row)))
    assert res.prediction["rul_pred"] == pytest.approx(r_ref.prediction["rul_pred"])
    for _, row in eng.iloc[31:40].iterrows():
        last = p1.process(p1.parse(_event(row)))
    assert last.prediction["history_len"] == 40  # true count, not the buffer length
