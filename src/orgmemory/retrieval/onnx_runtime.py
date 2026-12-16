"""Shared ONNX runtime helpers for the `.onnx` dense encoder and reranker loaders (#22).

ONNX models are exported with tokenizer and metadata sidecars by
`orgmemory.deploy.export_onnx`:

  * ``<model>.onnx``
  * ``<model>.tokenizer.json`` (``tokenizers.Tokenizer`` file)
  * ``<model>.json`` (query prefix, max length, activation)

Heavy runtime imports stay inside the functions so CI and the toy pipeline do not need onnxruntime
or tokenizers until an `.onnx` model is actually selected.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def metadata_path(model_path: str | Path) -> Path:
    path = Path(model_path)
    return path.with_name(path.stem + ".json")


def read_metadata(model_path: str | Path) -> dict[str, Any]:
    path = metadata_path(model_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def find_tokenizer(model_path: str | Path) -> Path:
    path = Path(model_path)
    for candidate in (path.with_name(path.stem + ".tokenizer.json"), path.parent / "tokenizer.json"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"ONNX tokenizer sidecar not found for {path}; expected {path.stem}.tokenizer.json"
    )


def load_tokenizer(model_path: str | Path, max_length: int) -> Any:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("ONNX models need tokenizers (pip install -r requirements.txt)") from exc
    tokenizer = Tokenizer.from_file(str(find_tokenizer(model_path)))
    tokenizer.enable_truncation(max_length=int(max_length))
    pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = tokenizer.token_to_id("<|endoftext|>")
    if pad_id is None:
        pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = 0
    pad_token = tokenizer.id_to_token(pad_id) or "<pad>"
    tokenizer.enable_padding(pad_id=int(pad_id), pad_token=pad_token)
    return tokenizer


def allowed_cpus() -> int:
    """CPUs this process may use: fewer than the machine has inside a Slurm job or a pinned container."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def load_session(model_path: str | Path) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("ONNX models need onnxruntime (pip install -r requirements.txt)") from exc
    options = ort.SessionOptions()
    if allowed_cpus() < (os.cpu_count() or 1):
        # the default is a thread per core of the machine; on 4 allowed CPUs they only wait for each other
        options.intra_op_num_threads = allowed_cpus()
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])


def input_names(session: Any) -> set[str]:
    get_inputs = getattr(session, "get_inputs", None)
    if get_inputs is None:
        return {"input_ids", "attention_mask"}
    return {item.name for item in get_inputs()}


def encode_batch(tokenizer: Any, items: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    encodings = tokenizer.encode_batch(items)
    ids = np.asarray([encoding.ids for encoding in encodings], dtype=np.int64)
    masks = []
    for encoding in encodings:
        mask = getattr(encoding, "attention_mask", None)
        if mask is None or len(mask) != len(encoding.ids):
            mask = [1] * len(encoding.ids)
        masks.append(mask)
    return ids, np.asarray(masks, dtype=np.int64)


def run(
    session: Any,
    names: set[str],
    ids: np.ndarray,
    masks: np.ndarray,
    output_names: list[str] | None = None,
) -> np.ndarray:
    feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": masks}
    if "token_type_ids" in names:
        feed["token_type_ids"] = np.zeros_like(ids)
    if names:
        feed = {key: value for key, value in feed.items() if key in names}
    raw = session.run(output_names, feed)
    array = raw[0] if isinstance(raw, (list, tuple)) else raw
    return np.asarray(array, dtype=np.float32)
