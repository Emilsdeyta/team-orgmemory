"""Merge the M3 LoRA adapter and export GGUF Q4_K_M (#22).

    python -m orgmemory.deploy.quantize --adapter runs/m3_seed42/adapter \\
        --llama-cpp-dir third_party/llama.cpp --out artifacts/current/models/m3.gguf
    python -m orgmemory.deploy.quantize --merged runs/m3_seed42/merged --out artifacts/current/models/m3.gguf

The flow mirrors `summarize.train_lora --merge-from`, then uses llama.cpp's converters on CPU:

  1. merge the LoRA adapter into the base Qwen2.5-1.5B-Instruct model (peft `merge_and_unload`);
  2. `convert_hf_to_gguf.py <merged> --outfile m3.f16.gguf --outtype f16`;
  3. `llama-quantize m3.f16.gguf m3.gguf Q4_K_M`.

The final GGUF and a `m3.json` provenance sidecar (sha256, size, quant type, base/adapter) are
written under `--out`; intermediate merged/f16 files live in a temporary directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orgmemory.utils.config import load_config
from orgmemory.utils.runs import file_sha256

DEFAULT_OUT = Path("artifacts/current/models/m3.gguf")
DEFAULT_QUANT_TYPE = "Q4_K_M"
DEFAULT_LLAMA_DIR = Path("third_party/llama.cpp")


def merge_lora(base: str, adapter: str | Path, out_dir: str | Path) -> Path:
    """Merge a LoRA adapter into `base` and write a standalone HF model to `out_dir`."""
    adapter_path = Path(adapter)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"M3 LoRA adapter not found: {adapter_path}")
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "M3 LoRA merge needs torch, transformers and peft (pip install -r requirements-gpu.txt)"
        ) from exc
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    merged = PeftModel.from_pretrained(model, str(adapter_path)).merge_and_unload()
    merged.save_pretrained(str(out))
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.save_pretrained(str(out))
    return out


def find_convert_script(
    llama_cpp_dir: str | Path = DEFAULT_LLAMA_DIR, explicit: str | Path | None = None
) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"llama.cpp conversion script not found: {path}")
        return path
    root = Path(llama_cpp_dir)
    for name in ("convert_hf_to_gguf.py", "convert.py"):
        candidate = root / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"llama.cpp conversion script not found under {root}; pass --convert-script or --llama-cpp-dir"
    )


def find_quantize_bin(
    llama_cpp_dir: str | Path = DEFAULT_LLAMA_DIR, explicit: str | Path | None = None
) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"llama.cpp quantize binary not found: {path}")
        return path
    root = Path(llama_cpp_dir)
    names = ["llama-quantize", "quantize"]
    if os.name == "nt":
        names = [f"{name}.exe" for name in names] + names
    candidates = [
        *(root / "build" / "bin" / name for name in names),
        *(root / name for name in names),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"llama.cpp quantize binary not found under {root}; pass --quantize-bin or --llama-cpp-dir"
    )


def convert_to_gguf(
    merged_dir: str | Path,
    out_gguf: str | Path,
    llama_cpp_dir: str | Path = DEFAULT_LLAMA_DIR,
    *,
    converter: str | Path | None = None,
    outtype: str = "f16",
    run: Callable[..., Any] | None = None,
    python: str = sys.executable,
) -> Path:
    merged = Path(merged_dir)
    if not merged.is_dir():
        raise FileNotFoundError(f"merged M3 model directory not found: {merged}")
    script = find_convert_script(llama_cpp_dir, converter)
    out = Path(out_gguf)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [python, str(script), str(merged), "--outfile", str(out), "--outtype", outtype]
    run_fn = run or subprocess.run
    run_fn(cmd, check=True)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"llama.cpp conversion produced no GGUF at {out}")
    return out


def quantize_gguf(
    float_gguf: str | Path,
    out_gguf: str | Path,
    quant_type: str = DEFAULT_QUANT_TYPE,
    llama_cpp_dir: str | Path = DEFAULT_LLAMA_DIR,
    *,
    quantize_bin: str | Path | None = None,
    run: Callable[..., Any] | None = None,
) -> Path:
    source = Path(float_gguf)
    if not source.is_file():
        raise FileNotFoundError(f"float GGUF not found: {source}")
    binary = find_quantize_bin(llama_cpp_dir, quantize_bin)
    out = Path(out_gguf)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(binary), str(source), str(out), quant_type]
    run_fn = run or subprocess.run
    run_fn(cmd, check=True)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"llama-quantize produced no GGUF at {out}")
    return out


def build_m3_gguf(
    out_path: str | Path = DEFAULT_OUT,
    *,
    base: str,
    adapter: str | Path | None = None,
    merged: str | Path | None = None,
    llama_cpp_dir: str | Path = DEFAULT_LLAMA_DIR,
    quant_type: str = DEFAULT_QUANT_TYPE,
    converter: str | Path | None = None,
    quantize_bin: str | Path | None = None,
    run: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Merge (unless `merged` is given), convert and quantise to the final GGUF artifact."""
    if adapter is None and merged is None:
        raise ValueError("either a LoRA adapter or an already merged model directory is required")
    if merged is not None and not Path(merged).is_dir():
        raise FileNotFoundError(f"merged M3 model directory not found: {merged}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="orgmemory-m3-gguf-") as tmp:
        work = Path(tmp)
        merged_dir = (
            Path(merged)
            if merged is not None
            else merge_lora(base, str(adapter), work / "merged")
        )
        float_gguf = work / "m3.f16.gguf"
        convert_to_gguf(
            merged_dir,
            float_gguf,
            llama_cpp_dir,
            converter=converter,
            outtype="f16",
            run=run,
        )
        quantize_gguf(
            float_gguf,
            out,
            quant_type,
            llama_cpp_dir,
            quantize_bin=quantize_bin,
            run=run,
        )
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"quantisation produced no GGUF at {out}")
    meta = {
        "kind": "gguf",
        "artifact": out.name,
        "format": quant_type,
        "base": base,
        "adapter": str(adapter) if adapter is not None else None,
        "merged": str(merged) if merged is not None else None,
        "sha256": file_sha256(out),
        "size_bytes": out.stat().st_size,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path = out.with_name(out.stem + ".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {**meta, "path": str(out), "metadata": str(meta_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=None, help="override of configs/default.yaml")
    parser.add_argument("--base", default=None, help="default: m3.base from config")
    parser.add_argument("--adapter", default=None, help="default: m3.adapter from config")
    parser.add_argument("--merged", default=None, help="already merged HF model directory")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--llama-cpp-dir",
        default=os.environ.get("LLAMA_CPP_DIR", str(DEFAULT_LLAMA_DIR)),
    )
    parser.add_argument("--convert-script", default=None)
    parser.add_argument("--quantize-bin", default=None)
    parser.add_argument("--quant-type", default=DEFAULT_QUANT_TYPE)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    m3 = cfg.get("m3", {})
    base = args.base or m3.get("base")
    if not base:
        raise ValueError("M3 base model not set in config (m3.base) and --base was not given")
    adapter = args.adapter
    if adapter is None and args.merged is None:
        adapter = m3.get("adapter")
    try:
        meta = build_m3_gguf(
            args.out,
            base=base,
            adapter=adapter,
            merged=args.merged,
            llama_cpp_dir=args.llama_cpp_dir,
            quant_type=args.quant_type,
            converter=args.convert_script,
            quantize_bin=args.quantize_bin,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"quantize: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
