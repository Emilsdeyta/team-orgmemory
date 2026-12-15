"""One folder per training run under `runs/` (layout: runs/README.md)."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import yaml

PACKAGES = ("torch", "transformers", "sentence-transformers", "datasets", "accelerate", "faiss-cpu", "numpy")


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def hardware() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"device": "cpu", "machine": platform.machine()}
    return {
        "device": torch.cuda.get_device_name(0),
        "memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


def write_run(
    run_dir: str | Path,
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    history: Sequence[dict[str, Any]] = (),
    meta: dict[str, Any] | None = None,
) -> Path:
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if history:
        fields = list(dict.fromkeys(k for row in history for k in row))
        with open(root / "history.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
    info = {
        "commit": git_commit(),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware(),
        "packages": package_versions(),
        **(meta or {}),
    }
    (root / "meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return root


def file_sha256(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
