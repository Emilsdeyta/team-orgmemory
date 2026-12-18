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


def for_seed(cfg: dict, seed: int) -> dict:
    """A copy of `cfg` with "{seed}" filled in: ablation rows name one checkpoint per seed."""

    def fill(value):
        if isinstance(value, dict):
            return {k: fill(v) for k, v in value.items()}
        if isinstance(value, list):
            return [fill(v) for v in value]
        return value.replace("{seed}", str(seed)) if isinstance(value, str) else value

    return fill(cfg)


def threshold(value) -> float | None:
    """A dev-tuned threshold: a number, or "off" when dev showed it should not be used.

    `null` in a config means "not tuned yet" (the ablation's readiness check refuses it on the test
    set); "off" means "tuned on dev and switched off". Both disable the cut-off at run time.
    """
    if value is None or value is False or (isinstance(value, str) and value.strip().lower() == "off"):
        return None  # False: an unquoted `off` in YAML 1.1 is parsed as a boolean
    if value is True:
        raise ValueError("a threshold cannot be `on`/`true`; give a number or \"off\"")
    return float(value)

