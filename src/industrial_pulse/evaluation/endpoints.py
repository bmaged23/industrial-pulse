"""Fixed evaluation endpoints for complete (run-to-failure) validation/holdout engines.

The official test set truncates each engine before failure and scores only its last observed
cycle. To mirror that on complete validation engines we draw a fixed, seeded set of truncation
cutoffs per engine, so every model is scored on the same endpoints.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_endpoints(
    df: pd.DataFrame,
    per_engine: int = 5,
    max_rul: int = 200,
    min_history: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Return (engine_key, cycle) rows sampled uniformly over eligible cycles of each engine.

    Eligible cycles have true RUL <= max_rul and at least `min_history` observed cycles.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for key, grp in df.sort_values(["engine_key", "cycle"]).groupby("engine_key", sort=True):
        elig = grp[(grp["rul"] <= max_rul) & (grp["cycle"] >= min_history)]
        if elig.empty:
            continue
        take = min(per_engine, len(elig))
        picks = np.sort(rng.choice(elig["cycle"].to_numpy(), size=take, replace=False))
        rows += [(key, int(c)) for c in picks]
    return pd.DataFrame(rows, columns=["engine_key", "cycle"])


def select_rows(features: pd.DataFrame, endpoints: pd.DataFrame) -> pd.DataFrame:
    out = features.merge(endpoints, on=["engine_key", "cycle"], how="inner", validate="one_to_one")
    if len(out) != len(endpoints):
        raise ValueError("Some endpoints are missing from the feature table")
    return out
