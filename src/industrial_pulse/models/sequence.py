"""PyTorch sequence RUL models: LSTM/GRU and a compact Transformer encoder.

Inputs are past-only windows ending at the prediction cycle, left-padded with a validity mask.
Recurrent models re-align each window so packing skips padding and the final valid state is
used. The Transformer uses sinusoidal positions, a key-padding mask and masked mean pooling
concatenated with the last (always valid) time step.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def right_align(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Move left-padded valid steps to the front. Returns (x_right, lengths)."""
    n, w, _ = x.shape
    lengths = mask.sum(dim=1).clamp(min=1)
    t = torch.arange(w, device=x.device).unsqueeze(0).expand(n, w)
    src = (t + (w - lengths).unsqueeze(1)) % w
    x_right = torch.gather(x, 1, src.unsqueeze(-1).expand_as(x))
    valid = t < lengths.unsqueeze(1)
    return x_right * valid.unsqueeze(-1), lengths


class RecurrentRUL(nn.Module):
    def __init__(
        self,
        n_channels: int,
        cell: str = "lstm",
        hidden: int = 64,
        layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.cell = cell
        self.rnn = rnn_cls(
            n_channels,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x_right, lengths = right_align(x, mask)
        packed = nn.utils.rnn.pack_padded_sequence(
            x_right, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.rnn(packed)
        if self.cell == "lstm":
            h = h[0]
        return self.head(h[-1]).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].unsqueeze(0)


class TransformerRUL(nn.Module):
    def __init__(
        self,
        n_channels: int,
        d_model: int = 64,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        ff_mult: int = 2,
    ):
        super().__init__()
        self.proj = nn.Linear(n_channels, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d_model, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.pos(self.proj(x)), src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(torch.cat([pooled, h[:, -1]], dim=-1)).squeeze(-1)


def build_sequence_model(family: str, n_channels: int, params: dict[str, Any]) -> nn.Module:
    if family in ("lstm", "gru"):
        return RecurrentRUL(
            n_channels,
            cell=family,
            hidden=int(params.get("hidden", 64)),
            layers=int(params.get("layers", 1)),
            dropout=float(params.get("dropout", 0.1)),
        )
    if family == "transformer":
        return TransformerRUL(
            n_channels,
            d_model=int(params.get("d_model", 64)),
            heads=int(params.get("heads", 4)),
            layers=int(params.get("layers", 2)),
            dropout=float(params.get("dropout", 0.1)),
        )
    raise ValueError(f"Unknown sequence family {family!r}")


def suggest_sequence_params(family: str, trial) -> dict[str, Any]:
    params: dict[str, Any] = {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }
    if family in ("lstm", "gru"):
        params["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128])
        params["layers"] = trial.suggest_int("layers", 1, 2)
    else:
        params["d_model"] = trial.suggest_categorical("d_model", [32, 64, 128])
        params["heads"] = trial.suggest_categorical("heads", [2, 4])
        params["layers"] = trial.suggest_int("layers", 1, 3)
    return params


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
