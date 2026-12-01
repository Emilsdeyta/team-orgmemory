"""Load an experiment config on top of configs/default.yaml (nested keys are merged, not replaced)."""

from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT = Path("configs/default.yaml")


def merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = (
            merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
        )
    return out


def load_config(path: str | Path | None = None, default: str | Path = DEFAULT) -> dict:
    with open(default, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if path is not None and Path(path) != Path(default):
        with open(path, encoding="utf-8") as f:
            cfg = merge(cfg, yaml.safe_load(f) or {})
    return cfg
