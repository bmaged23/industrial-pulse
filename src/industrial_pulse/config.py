"""Config loading with clear failures on invalid paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def project_root() -> Path:
    env = os.environ.get("INDUSTRIAL_PULSE_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def data_dir() -> Path:
    return Path(os.environ.get("INDUSTRIAL_PULSE_DATA", project_root() / "data"))


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open() as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {p} must be a YAML mapping, got {type(cfg).__name__}")
    base = cfg.pop("extends", None)
    if base:
        parent = load_config(p.parent / base)
        cfg = deep_merge(parent, cfg)
    return cfg


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def check_subsets(subsets: list[str]) -> list[str]:
    bad = [s for s in subsets if s not in SUBSETS]
    if bad:
        raise ValueError(f"Unknown subset(s) {bad}; expected among {SUBSETS}")
    return list(subsets)
