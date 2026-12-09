import numpy as np
import pandas as pd
import pytest

from industrial_pulse.features.pipeline import (
    FeatureConfig,
    FeaturePipeline,
    cap_target,
    make_windows,
)
from tests.fixtures.synthetic import synthetic_frame


@pytest.fixture
def frame():
    return synthetic_frame(5, seed=1)


def test_fit_drops_constant_sensors_from_train(frame):
    pipe = FeaturePipeline(FeatureConfig()).fit(frame)
    assert "sensor_01" in pipe.dropped_sensors_ and "sensor_05" in pipe.dropped_sensors_
    assert "sensor_02" in pipe.sensors_


def test_fit_refuses_official_test_rows(frame):
    bad = frame.assign(partition="test")
    with pytest.raises(AssertionError):
        FeaturePipeline().fit(bad)


def test_features_are_causal(frame):
    """Changing future rows must not change features at earlier cycles."""
    pipe = FeaturePipeline(FeatureConfig()).fit(frame)
    before = pipe.transform(frame)
    key = frame["engine_key"].iloc[0]
    t_cut = 20
    altered = frame.copy()
    future = (altered["engine_key"] == key) & (altered["cycle"] > t_cut)
    altered.loc[future, pipe.sensors_] += 1000.0
    after = pipe.transform(altered)
    past = (before["engine_key"] == key) & (before["cycle"] <= t_cut)
    pd.testing.assert_frame_equal(
        before.loc[past, pipe.feature_names_], after.loc[past, pipe.feature_names_]
    )


def test_no_forbidden_columns_in_features(frame):
    pipe = FeaturePipeline(FeatureConfig()).fit(frame)
    for forbidden in ("rul", "engine_key", "unit_id", "cycle"):
        assert forbidden not in pipe.feature_names_


def test_cycle_only_with_ablation_flag(frame):
    pipe = FeaturePipeline(FeatureConfig(include_cycle=True)).fit(frame)
    assert "cycle" in pipe.feature_names_


def test_rolling_values_hand_checked(frame):
    cfg = FeatureConfig(windows=(5,), stats=("mean", "std", "slope", "delta"))
    pipe = FeaturePipeline(cfg).fit(frame)
    out = pipe.transform(frame)
    normed = pipe.normalize(frame).sort_values(["engine_key", "cycle"]).reset_index(drop=True)
    key = normed["engine_key"].iloc[0]
    e = normed[normed["engine_key"] == key]["sensor_02"].to_numpy()
    o = out[out["engine_key"] == key]
    np.testing.assert_allclose(o["sensor_02__mean5"].iloc[9], e[5:10].mean(), rtol=1e-9)
    np.testing.assert_allclose(o["sensor_02__std5"].iloc[9], e[5:10].std(), rtol=1e-9)
    slope = np.polyfit(np.arange(5), e[5:10], 1)[0]
    np.testing.assert_allclose(o["sensor_02__slope5"].iloc[9], slope, rtol=1e-6)
    np.testing.assert_allclose(o["sensor_02__delta5"].iloc[9], e[9] - e[4], rtol=1e-9)
    # warm-up: first row has std 0, slope 0, delta 0
    assert o["sensor_02__std5"].iloc[0] == 0 and o["sensor_02__slope5"].iloc[0] == 0
    assert o["sensor_02__delta5"].iloc[0] == 0


def test_last_row_only_depends_on_recent_history(frame):
    """Online parity: a buffer of max(window) cycles reproduces the offline last-row features."""
    pipe = FeaturePipeline(FeatureConfig()).fit(frame)
    offline = pipe.transform(frame)
    key = frame["engine_key"].iloc[0]
    eng = frame[frame["engine_key"] == key]
    w = max(pipe.config.windows)
    buffer = eng.iloc[-(w + 1) :]
    online = pipe.transform(buffer)
    last_off = offline[offline["engine_key"] == key].iloc[-1][pipe.feature_names_]
    last_on = online.iloc[-1][pipe.feature_names_]
    np.testing.assert_allclose(last_on.to_numpy(float), last_off.to_numpy(float), atol=1e-9)


def test_online_offline_features_are_bit_identical_on_flat_stretches(frame):
    """Running-sum rolling stats leave ~1e-14 noise that depends on the preceding history; a tree
    split at exactly 0 (slope of a flat sensor) then disagrees between the offline path and the
    truncated online buffer. Features are rounded so both paths agree exactly."""
    frame = frame.copy()
    key = frame["engine_key"].iloc[0]
    sensor = [c for c in frame.columns if c.startswith("sensor_")][1]
    rows = frame["engine_key"] == key
    flat = frame.index[rows][-60:]
    frame.loc[flat, sensor] = frame.loc[flat[0], sensor]  # a flat stretch at the end of the engine
    pipe = FeaturePipeline(FeatureConfig()).fit(frame)
    offline = pipe.transform(frame)
    eng = frame[rows]
    online = pipe.transform(eng.iloc[-(max(pipe.config.windows) + 1) :])
    off_last = offline[offline["engine_key"] == key].iloc[-1][pipe.feature_names_].to_numpy(float)
    on_last = online.iloc[-1][pipe.feature_names_].to_numpy(float)
    np.testing.assert_array_equal(on_last, off_last)


def test_regime_normalization_fits_and_falls_back():
    df = synthetic_frame(6, seed=2)
    rng = np.random.default_rng(0)
    df[["setting_1", "setting_2", "setting_3"]] = rng.choice([0.0, 10.0, 20.0], size=(len(df), 3))
    pipe = FeaturePipeline(FeatureConfig(normalization="regime", n_regimes=3)).fit(df)
    assert pipe.regime_diagnostics_["n_regimes"] == 3
    out = pipe.transform(df)
    assert np.isfinite(out[pipe.feature_names_].to_numpy()).all()


def test_save_load_roundtrip_and_checksum(tmp_path, frame):
    pipe = FeaturePipeline(FeatureConfig()).fit(frame)
    sha = pipe.save(tmp_path / "p.pkl")
    loaded = FeaturePipeline.load(tmp_path / "p.pkl", expected_sha256=sha)
    pd.testing.assert_frame_equal(pipe.transform(frame), loaded.transform(frame))
    with pytest.raises(ValueError):
        FeaturePipeline.load(tmp_path / "p.pkl", expected_sha256="0" * 64)


def test_windows_left_padded_with_mask(frame):
    pipe = FeaturePipeline(FeatureConfig()).fit(frame)
    normed = pipe.normalize(frame)
    X, mask, ends = make_windows(normed, pipe.sensors_, window=30)
    first = ends.index[ends["cycle"] == 1][0]
    assert mask[first].sum() == 1 and mask[first, -1]
    assert np.all(X[first, :-1] == 0)
    deep = ends.index[ends["cycle"] == 35][0]
    assert mask[deep].all()


def test_cap_target():
    np.testing.assert_array_equal(cap_target([10, 200], 125), [10, 125])
    np.testing.assert_array_equal(cap_target([10, 200], None), [10, 200])


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        FeatureConfig.from_dict({"bogus": 1})
