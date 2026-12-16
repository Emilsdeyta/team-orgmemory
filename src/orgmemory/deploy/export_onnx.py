"""Export M1 dense encoder and M2 reranker checkpoints to ONNX int8 (#22).

    python -m orgmemory.deploy.export_onnx --seed 42
    python -m orgmemory.deploy.export_onnx --m1 checkpoints/m1/seed42 \\
        --m2 checkpoints/m2_time/seed42 --out-dir artifacts/current/models

Each checkpoint is exported to float ONNX on CPU with its tokenizer, then dynamically quantised to
int8 with onnxruntime. Outputs under `--out-dir` (default `artifacts/current/models`):

  * ``m1.onnx`` + ``m1.tokenizer.json`` + ``m1.json`` for the dense encoder;
  * ``m2.onnx`` + ``m2.tokenizer.json`` + ``m2.json`` for the reranker.

The retrieval loaders (`retrieval/dense.py`, `retrieval/rerank.py`) read these sidecars so the
exported models run without sentence-transformers or torch on the CPU-only API image.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orgmemory.retrieval.dense import checkpoint_fingerprint
from orgmemory.utils.runs import file_sha256

DEFAULT_OUT_DIR = Path("artifacts/current/models")
DEFAULT_MAX_TOKENS = 256


def _import_export_stack() -> tuple[Any, Any, Any]:
    try:
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "ONNX export needs torch and sentence-transformers (pip install -r requirements-gpu.txt)"
        ) from exc
    return torch, SentenceTransformer, CrossEncoder


def _save_tokenizer(tokenizer: Any, sidecar: Path) -> None:
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        backend.save(str(sidecar))
        return
    with tempfile.TemporaryDirectory(prefix="orgmemory-tokenizer-") as tmp:
        tokenizer.save_pretrained(tmp)
        source = Path(tmp) / "tokenizer.json"
        if not source.is_file():
            raise RuntimeError("checkpoint tokenizer has no tokenizer.json; use a fast tokenizer")
        shutil.copyfile(source, sidecar)


def _torch_onnx_export(
    module: Any,
    inputs: tuple[Any, ...],
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> None:
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(module, inputs, str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(module, inputs, str(out_path), **kwargs)


def _write_m1_fp32(checkpoint: Path, fp32_path: Path, out_path: Path) -> dict[str, Any]:
    torch, SentenceTransformer, _ = _import_export_stack()
    from orgmemory.retrieval.dense import BGE_QUERY_PREFIX

    model = SentenceTransformer(str(checkpoint), device="cpu")
    tokenizer = model.tokenizer
    stored = (getattr(model, "prompts", None) or {}).get("query")
    query_prefix = stored if stored is not None else (
        BGE_QUERY_PREFIX if "bge-" in checkpoint.name.lower() else ""
    )
    max_length = int(getattr(model, "max_seq_length", 512) or 512)

    class Encoder(torch.nn.Module):
        def __init__(self, wrapped: Any) -> None:
            super().__init__()
            self.wrapped = wrapped

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            features = {"input_ids": input_ids, "attention_mask": attention_mask}
            out = self.wrapped.forward(features)
            embeddings = out["sentence_embedding"] if isinstance(out, dict) else out
            if embeddings.ndim == 3:
                embeddings = embeddings[:, 0]
            return torch.nn.functional.normalize(embeddings.float(), p=2, dim=-1)

    dummy = tokenizer("query", return_tensors="pt")
    input_ids = dummy["input_ids"].to(torch.long)
    attention_mask = dummy["attention_mask"].to(torch.long)
    _torch_onnx_export(
        Encoder(model).eval(),
        (input_ids, attention_mask),
        fp32_path,
        ["input_ids", "attention_mask"],
        ["sentence_embedding"],
        {
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "sentence_embedding": {0: "batch"},
        },
    )
    _save_tokenizer(tokenizer, out_path.with_name(out_path.stem + ".tokenizer.json"))
    return {
        "kind": "dense_encoder",
        "query_prefix": str(query_prefix),
        "max_length": max_length,
        "normalize": True,
        "source_checkpoint": str(checkpoint),
    }


def _write_m2_fp32(
    checkpoint: Path, fp32_path: Path, out_path: Path, max_tokens: int
) -> dict[str, Any]:
    torch, _, CrossEncoder = _import_export_stack()
    cross_encoder = CrossEncoder(
        str(checkpoint), num_labels=1, max_length=max_tokens, device="cpu"
    )
    tokenizer = cross_encoder.tokenizer
    base_model = cross_encoder.model

    class Reranker(torch.nn.Module):
        def __init__(self, wrapped: Any) -> None:
            super().__init__()
            self.wrapped = wrapped

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            logits = self.wrapped(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits
            return torch.sigmoid(logits.reshape(-1))

    dummy = tokenizer(
        "query", "passage", return_tensors="pt", truncation=True, max_length=max_tokens
    )
    input_ids = dummy["input_ids"].to(torch.long)
    attention_mask = dummy["attention_mask"].to(torch.long)
    _torch_onnx_export(
        Reranker(base_model).eval(),
        (input_ids, attention_mask),
        fp32_path,
        ["input_ids", "attention_mask"],
        ["scores"],
        {
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "scores": {0: "batch"},
        },
    )
    _save_tokenizer(tokenizer, out_path.with_name(out_path.stem + ".tokenizer.json"))
    return {
        "kind": "reranker",
        "max_tokens": max_tokens,
        "output_activation": "sigmoid",
        "source_checkpoint": str(checkpoint),
    }


def quantize_int8(
    src: str | Path,
    dst: str | Path,
    *,
    quantizer: Callable[[Path, Path], None] | None = None,
) -> Path:
    """Dynamically quantise a float ONNX model to int8 (or use the injected `quantizer`)."""
    src_path, dst_path = Path(src), Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if quantizer is None:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
        except ImportError as exc:
            raise ImportError(
                "ONNX int8 quantisation needs onnxruntime (pip install -r requirements.txt)"
            ) from exc

        def run_quantizer(model_input: Path, model_output: Path) -> None:
            quantize_dynamic(
                model_input=str(model_input),
                model_output=str(model_output),
                weight_type=QuantType.QInt8,
                # 7-bit weights: 8-bit ones overflow on x86 CPUs without VNNI and change the ranking.
                reduce_range=True,
            )

        quantizer = run_quantizer
    quantizer(src_path, dst_path)
    if not dst_path.is_file() or dst_path.stat().st_size == 0:
        raise RuntimeError(f"ONNX quantisation produced no file at {dst_path}")
    return dst_path


def _finish_export(
    checkpoint: Path, out_path: Path, fp32_path: Path, meta: dict[str, Any]
) -> dict[str, Any]:
    tokenizer_sidecar = out_path.with_name(out_path.stem + ".tokenizer.json")
    if not tokenizer_sidecar.is_file():
        raise RuntimeError(f"export did not write tokenizer sidecar {tokenizer_sidecar}")
    result = {
        **meta,
        "source_sha256": checkpoint_fingerprint(str(checkpoint)),
        "format": "onnx_int8",
        "artifact": out_path.name,
        "sha256": file_sha256(out_path),
        "size_bytes": out_path.stat().st_size,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path = out_path.with_name(out_path.stem + ".json")
    meta_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return {
        "path": str(out_path),
        "metadata": str(meta_path),
        "sha256": result["sha256"],
        "size_bytes": result["size_bytes"],
    }


def _require_checkpoint(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} checkpoint not found: {path}")


def export_m1(
    checkpoint: str | Path,
    out_path: str | Path,
    *,
    quantizer: Callable[[Path, Path], None] | None = None,
    writer: Callable[[Path, Path, Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    checkpoint_path, out = Path(checkpoint), Path(out_path)
    _require_checkpoint(checkpoint_path, "M1")
    out.parent.mkdir(parents=True, exist_ok=True)
    write = writer or _write_m1_fp32
    with tempfile.TemporaryDirectory(prefix="orgmemory-m1-onnx-") as tmp:
        fp32 = Path(tmp) / "m1.fp32.onnx"
        meta = write(checkpoint_path, fp32, out)
        quantize_int8(fp32, out, quantizer=quantizer)
    return _finish_export(checkpoint_path, out, fp32, meta)


def export_m2(
    checkpoint: str | Path,
    out_path: str | Path,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    quantizer: Callable[[Path, Path], None] | None = None,
    writer: Callable[[Path, Path, Path, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    checkpoint_path, out = Path(checkpoint), Path(out_path)
    _require_checkpoint(checkpoint_path, "M2")
    out.parent.mkdir(parents=True, exist_ok=True)
    write = writer or _write_m2_fp32
    with tempfile.TemporaryDirectory(prefix="orgmemory-m2-onnx-") as tmp:
        fp32 = Path(tmp) / "m2.fp32.onnx"
        meta = write(checkpoint_path, fp32, out, max_tokens)
        quantize_int8(fp32, out, quantizer=quantizer)
    return _finish_export(checkpoint_path, out, fp32, meta)


def export_all(
    m1_checkpoint: str | Path,
    m2_checkpoint: str | Path,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    m1_writer: Callable[[Path, Path, Path], dict[str, Any]] | None = None,
    m2_writer: Callable[[Path, Path, Path, int], dict[str, Any]] | None = None,
    quantizer: Callable[[Path, Path], None] | None = None,
) -> dict[str, dict[str, Any]]:
    out = Path(out_dir)
    return {
        "m1": export_m1(
            m1_checkpoint, out / "m1.onnx", quantizer=quantizer, writer=m1_writer
        ),
        "m2": export_m2(
            m2_checkpoint,
            out / "m2.onnx",
            max_tokens=max_tokens,
            quantizer=quantizer,
            writer=m2_writer,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=42, help="default M1/M2 seed-tagged checkpoints")
    parser.add_argument("--m1", default=None, help="default: checkpoints/m1/seed<seed>")
    parser.add_argument("--m2", default=None, help="default: checkpoints/m2_time/seed<seed>")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    args = parser.parse_args(argv)
    m1 = args.m1 or f"checkpoints/m1/seed{args.seed}"
    m2 = args.m2 or f"checkpoints/m2_time/seed{args.seed}"
    try:
        records = export_all(m1, m2, args.out_dir, max_tokens=args.max_tokens)
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        print(f"export_onnx: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(records, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
