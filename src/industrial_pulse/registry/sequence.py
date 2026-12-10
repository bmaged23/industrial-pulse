"""Serving wrapper for a sequence RUL model (Transformer / LSTM / GRU) inside a release.

The release stores the weights as a PyTorch checkpoint loaded with `weights_only=True` (no
arbitrary unpickling) after its SHA-256 is verified. Inputs are the release's normalised sensors
over the last `window` cycles, left-padded with a validity mask, exactly as in Task 1 training
(`features.pipeline.make_windows`). torch is imported lazily so tree-model releases never need it.

Serving runs in float64 (weights are trained and stored in float32). In float32 a CPU math
library may round the last bit differently depending on memory alignment or the machine, which
showed up as 1e-5-cycle live/offline differences on CI; in float64 that noise is ~1e-13, far below
the 1e-5 parity gate, so the gate stays strict and machine-independent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from industrial_pulse.features.pipeline import FeaturePipeline, make_windows
from industrial_pulse.utils.runinfo import file_hash

TARGET_SCALE = 125.0  # the network predicts RUL / 125 (same as training/rul_sequence.py)


class SequenceRUL:
    input_kind = "window"

    def __init__(
        self,
        module: Any,
        family: str,
        params: dict[str, Any],
        channels: list[str],
        window: int,
    ):
        self.module = module.double().eval()
        self.family = family
        self.params = dict(params)
        self.channels = list(channels)
        self.window = int(window)

    # ------------------------------------------------------------------ persistence
    def checkpoint(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "params": self.params,
            "n_channels": len(self.channels),
            "state_dict": {k: v.float() for k, v in self.module.state_dict().items()},
        }

    def save(self, path: Path) -> None:
        import torch

        torch.save(self.checkpoint(), path)

    @classmethod
    def load(cls, path: Path, sha256: str, channels: list[str], window: int) -> SequenceRUL:
        import torch

        from industrial_pulse.models.sequence import build_sequence_model

        if file_hash(path) != sha256:
            raise ValueError(f"Checksum mismatch for {path}; refusing to load")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        module = build_sequence_model(ckpt["family"], int(ckpt["n_channels"]), ckpt["params"])
        module.load_state_dict(ckpt["state_dict"])
        if int(ckpt["n_channels"]) != len(channels):
            raise ValueError("checkpoint channel count differs from the release's channel list")
        return cls(module, ckpt["family"], ckpt["params"], channels, window)

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.module.parameters()))

    # ------------------------------------------------------------------ inference
    def windows(
        self, pipe: FeaturePipeline, frame: pd.DataFrame, endpoints: pd.DataFrame | None = None
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        return make_windows(pipe.normalize(frame), self.channels, self.window, endpoints)

    def raw_output(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Unclipped model output in cycles. Rows are run ONE AT A TIME so the result for a
        window never depends on which other windows share the batch: the live path (one event)
        and the offline path (whole trajectories) give bit-identical numbers."""
        import torch

        out = np.empty(len(X), dtype=np.float64)
        with torch.inference_mode():
            for i in range(len(X)):
                xb = torch.from_numpy(np.ascontiguousarray(X[i : i + 1], dtype=np.float64))
                mb = torch.from_numpy(np.ascontiguousarray(M[i : i + 1]))
                out[i] = float(self.module(xb, mb)[0]) * TARGET_SCALE
        return out

    def predict_windows(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        return np.clip(self.raw_output(X, M), 0.0, None)
