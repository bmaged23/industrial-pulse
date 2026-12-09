import numpy as np
import pytest

torch = pytest.importorskip("torch")

from industrial_pulse.models.sequence import build_sequence_model, right_align  # noqa: E402

pytestmark = pytest.mark.torch


def test_right_align_moves_valid_steps_to_front():
    x = torch.zeros(2, 4, 1)
    x[0, 2:, 0] = torch.tensor([1.0, 2.0])  # length 2, left-padded
    x[1, :, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    mask = torch.tensor([[False, False, True, True], [True, True, True, True]])
    xr, lengths = right_align(x, mask)
    assert lengths.tolist() == [2, 4]
    assert xr[0, :, 0].tolist() == [1.0, 2.0, 0.0, 0.0]
    assert xr[1, :, 0].tolist() == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("family", ["lstm", "gru", "transformer"])
def test_padding_values_do_not_change_output(family):
    torch.manual_seed(0)
    model = build_sequence_model(family, 3, {"hidden": 8, "d_model": 8, "heads": 2, "layers": 1})
    model.eval()
    x = torch.randn(2, 6, 3)
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[0, :3] = False
    x_a = x.clone()
    x_a[0, :3] = 0.0
    x_b = x.clone()
    x_b[0, :3] = 99.0  # garbage in the padded region
    with torch.no_grad():
        ya, yb = model(x_a, mask), model(x_b, mask)
    assert ya.shape == (2,)
    torch.testing.assert_close(ya, yb, atol=1e-5, rtol=1e-5)


def test_tiny_training_smoke_reduces_loss():
    from industrial_pulse.training.rul_sequence import fit_sequence

    rng = np.random.default_rng(0)
    n, w, c = 256, 10, 3
    X = rng.normal(size=(n, w, c)).astype(np.float32)
    y = (X[:, -1, 0] * 20 + 60).clip(0, None)
    M = np.ones((n, w), dtype=bool)
    data = {"Xtr": X, "Mtr": M, "ytr": y, "Xva": X[:64], "Mva": M[:64], "yva": y[:64]}
    model, hist = fit_sequence(
        "gru", {"hidden": 16, "lr": 3e-3, "batch_size": 32}, data, 0, "cpu", 15, 15
    )
    first, best = hist["history"][0]["val_rmse"], hist["best_val_rmse"]
    assert best < first
