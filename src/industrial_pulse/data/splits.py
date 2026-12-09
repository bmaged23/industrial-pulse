"""Engine-level split manifests. Splits happen before any scaling, windowing or tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from industrial_pulse.utils.runinfo import json_hash, utc_now, write_json

SPLIT_NAMES = ("train", "validation", "holdout")


class LeakageError(AssertionError):
    pass


def make_split(
    engine_keys_by_subset: dict[str, list[str]],
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict:
    """Split official TRAIN engines into train/validation/holdout, stratified by subset."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"Split fractions must sum to 1, got {fractions}")
    rng = np.random.default_rng(seed)
    parts: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for subset in sorted(engine_keys_by_subset):
        keys = sorted(engine_keys_by_subset[subset])
        order = rng.permutation(len(keys))
        n = len(keys)
        n_train = int(round(fractions[0] * n))
        n_val = int(round(fractions[1] * n))
        shuffled = [keys[i] for i in order]
        parts["train"] += shuffled[:n_train]
        parts["validation"] += shuffled[n_train : n_train + n_val]
        parts["holdout"] += shuffled[n_train + n_val :]
    parts = {k: sorted(v) for k, v in parts.items()}
    assert_disjoint(parts)
    body = {
        "seed": seed,
        "fractions": dict(zip(SPLIT_NAMES, fractions, strict=True)),
        "subsets": sorted(engine_keys_by_subset),
        "engines": parts,
        "counts": {k: len(v) for k, v in parts.items()},
        "note": "Official TEST engines are locked and not part of this split.",
    }
    body["split_id"] = "split-" + json_hash(body)[:12]
    body["created_at"] = utc_now()
    return body


def assert_disjoint(parts: dict[str, list[str]]) -> None:
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = set(parts[a]) & set(parts[b])
            if overlap:
                raise LeakageError(f"Engines appear in both {a} and {b}: {sorted(overlap)[:5]}")
    for name, keys in parts.items():
        if any("/test/" in k for k in keys):
            raise LeakageError(f"Official test engines found in split '{name}'")


def save_split(split: dict, path: Path) -> None:
    write_json(path, split)


def load_split(path: Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {p}. Run `industrial-pulse data prepare`."
        )
    split = json.loads(p.read_text())
    assert_disjoint(split["engines"])
    return split
