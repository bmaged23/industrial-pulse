"""A likely range around a remaining-life estimate, from the model's own past mistakes.

The model predicts one number. The range comes from engines with a known end that it did not learn
from (the validation and held-out engines): for estimates of a similar size, how far off was it?
The lower side is the cautious one (the truth falls below it about 1 time in 20, above the upper
about 1 in 10), measured on those engines. It is a guide, not a guarantee.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

EDGES = (30.0, 80.0)  # groups by the size of the estimate: close, worn, healthy
LOWER_Q, UPPER_Q = 0.05, 0.90
MIN_ROWS = 30  # fewer cases than this in a group say too little


def group(estimate: float) -> int:
    return sum(estimate >= edge for edge in EDGES)


def table(estimates: Sequence[float], truths: Sequence[float]) -> dict[int, tuple[float, float]]:
    """Per group: what to add to an estimate to get the lower and the upper number."""
    est = np.asarray(estimates, dtype=float)
    err = np.asarray(truths, dtype=float) - est
    groups = np.array([group(e) for e in est])
    out = {}
    for g in range(len(EDGES) + 1):
        e = err[groups == g]
        if len(e) >= MIN_ROWS:
            lo, hi = np.quantile(e, [LOWER_Q, UPPER_Q])
            out[g] = (float(lo), float(hi))
    return out


def likely(estimate: float, offsets: dict[int, tuple[float, float]]) -> dict[str, Any] | None:
    """The range for one estimate. Healthy engines get only the lower number: the model cannot
    tell how much longer than that they will last."""
    g = group(estimate)
    if g not in offsets:
        return None
    lo, hi = offsets[g]
    low = max(0, math.floor(estimate + lo))
    if g == len(EDGES):
        return {"low": low, "high": None, "text": f"Likely at least {low} flights"}
    high = max(low, math.ceil(estimate + hi))
    return {"low": low, "high": high, "text": f"Likely between {low} and {high} flights"}


@lru_cache(maxsize=4)
def _offsets(release_dir: str) -> dict[int, tuple[float, float]]:
    from industrial_pulse.api.retrain import release_config_path
    from industrial_pulse.config import data_dir, load_config
    from industrial_pulse.data.prepare import load_processed
    from industrial_pulse.data.splits import load_split
    from industrial_pulse.registry.bundle import ModelBundle

    bundle = ModelBundle.load(Path(release_dir))
    cfg = load_config(release_config_path())
    split = load_split(data_dir() / cfg["split_file"])["engines"]
    keys = set(split["validation"]) | set(split["holdout"])
    frame = load_processed(data_dir(), bundle.manifest["subsets"], "train")
    frame = frame[frame["engine_key"].isin(keys)]
    rows = frame[["engine_key", "cycle", "rul"]].merge(
        bundle.predict_frame(frame)[["engine_key", "cycle", "rul_pred"]],
        on=["engine_key", "cycle"],
    )
    rows = rows[rows["rul_pred"].notna()]
    return table(rows["rul_pred"], rows["rul"])


def offsets_for(releases_dir: Path, release_id: str) -> dict[int, tuple[float, float]]:
    """Cached per release; empty when the data to measure it is not available."""
    try:
        return _offsets(str(Path(releases_dir) / release_id))
    except Exception:  # an estimate without a range is better than no page
        log.warning("no likely range for release %s", release_id, exc_info=True)
        return {}
