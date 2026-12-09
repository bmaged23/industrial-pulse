"""Time-series attribution for sequence RUL models: Integrated Gradients and occlusion.

Replacement values for occlusion come from a healthy training reference window (never from
future cycles). Overlapping occlusion windows interact and need not add up to the prediction.
"""

from __future__ import annotations

import numpy as np
import torch


def integrated_gradients(
    model, X: np.ndarray, M: np.ndarray, baseline: np.ndarray, n_steps: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Captum IG; returns attributions (N, W, C) in model output units and convergence deltas.

    The model must be in eval mode. Attribution = (x - x') * integral of gradients along the
    straight path.
    """
    from captum.attr import IntegratedGradients

    model.eval()
    x = torch.from_numpy(X).float()
    m = torch.from_numpy(M)
    b = torch.from_numpy(np.broadcast_to(baseline, X.shape).copy()).float()
    attrs, deltas = [], []
    for i in range(len(x)):
        mask_i = m[i : i + 1]

        def f(inp, mask_i=mask_i):
            return model(inp, mask_i.expand(inp.shape[0], -1))

        ig = IntegratedGradients(f)
        a, d = ig.attribute(
            x[i : i + 1], baselines=b[i : i + 1], n_steps=n_steps, return_convergence_delta=True
        )
        attrs.append(a.detach().numpy()[0])
        deltas.append(float(d.detach().abs().item()))
    return np.stack(attrs), np.asarray(deltas)


@torch.no_grad()
def _predict(model, X, M):
    return model(torch.from_numpy(X).float(), torch.from_numpy(M)).numpy()


def window_occlusion(
    model,
    X: np.ndarray,
    M: np.ndarray,
    baseline: np.ndarray,
    width: int = 5,
    stride: int | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Replace contiguous time windows (all channels) with baseline values.

    Returns signed change (occluded - original) of shape (N, n_windows) and the window spans.
    """
    model.eval()
    _, W, _ = X.shape
    stride = stride or width
    spans = [(s, min(s + width, W)) for s in range(0, W - width + 1, stride)]
    base_pred = _predict(model, X, M)
    out = np.zeros((len(X), len(spans)))
    for j, (a, b) in enumerate(spans):
        Xo = X.copy()
        Xo[:, a:b] = np.where(M[:, a:b, None], baseline[a:b], Xo[:, a:b])
        out[:, j] = _predict(model, Xo, M) - base_pred
    return out, spans


def sensor_window_occlusion(model, X, M, baseline) -> np.ndarray:
    """Mask one sensor across the whole window; signed change per channel (N, C)."""
    base_pred = _predict(model, X, M)
    out = np.zeros((len(X), X.shape[2]))
    for c in range(X.shape[2]):
        Xo = X.copy()
        Xo[:, :, c] = np.where(M, baseline[:, c], Xo[:, :, c])
        out[:, c] = _predict(model, Xo, M) - base_pred
    return out


def occlusion_fidelity(model, X, M, baseline, changes, spans, seed: int = 0) -> dict[str, float]:
    """Mask the top-ranked window vs a random window (same width); mean |prediction change|."""
    rng = np.random.default_rng(seed)
    base_pred = _predict(model, X, M)
    top = np.abs(changes).argmax(axis=1)
    rand = rng.integers(0, len(spans), size=len(X))

    def masked(choice):
        Xo = X.copy()
        for i, j in enumerate(choice):
            a, b = spans[j]
            Xo[i, a:b] = np.where(M[i, a:b, None], baseline[a:b], Xo[i, a:b])
        return np.abs(_predict(model, Xo, M) - base_pred).mean()

    return {
        "top_window_abs_change": float(masked(top)),
        "random_window_abs_change": float(masked(rand)),
    }
