"""Unit tests for the CPU-only deployment benchmark (#23)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from orgmemory.deploy.bench_cpu import (
    benchmark_pipeline,
    scan_artifact_sizes,
    summarize_samples,
)
from orgmemory.deploy.bench_cpu import (
    main as bench_main,
)

ROOT = Path(__file__).resolve().parents[1]
DEV_YAML = ROOT / "configs" / "dev.yaml"
DEFAULT_YAML = ROOT / "configs" / "default.yaml"
TOY_JSONL = ROOT / "tests" / "fixtures" / "toy_org.jsonl"


def test_summarize_samples_and_artifact_scan(tmp_path: Path):
    stats = summarize_samples([float(x) for x in range(1, 101)])
    assert stats["p50_ms"] == pytest.approx(50.5)
    assert stats["p95_ms"] == pytest.approx(95.05)
    assert stats["max_ms"] == 100.0

    art = tmp_path / "artifacts"
    (art / "models").mkdir(parents=True)
    (art / "bm25").mkdir(parents=True)
    (art / "models" / "m1.onnx").write_bytes(b"x" * (2 * 1024 * 1024))
    (art / "models" / "m3.gguf").write_bytes(b"y" * (3 * 1024 * 1024))
    (art / "bm25" / "index.bin").write_bytes(b"z" * (1024 * 1024))

    sizes = scan_artifact_sizes(art)
    assert sizes["m1_onnx_mb"] == pytest.approx(2.0)
    assert sizes["m3_gguf_mb"] == pytest.approx(3.0)
    assert sizes["bm25_dir_mb"] == pytest.approx(1.0)
    assert sizes["total_artifacts_mb"] == pytest.approx(6.0)


def test_benchmark_pipeline_and_cli_on_toy_corpus(tmp_path: Path, pipe, personas):
    res = benchmark_pipeline(
        pipe,
        ["What is the West pipeline budget?", "What is the litigation reserve?"],
        personas["ceo"],
        warmup=2,
        repeats=6,
    )
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert res["warmup_queries"] == 2
    assert res["timed_queries"] == 6
    assert res["corpus_messages"] == 7
    assert res["throughput_qps"] > 0
    assert res["peak_rss_mb"] > 0
    assert set(res["stages"]) >= {"plan", "retrieve", "expand", "rerank", "resolve", "answer"}
    assert res["end_to_end"]["p95_ms"] >= res["end_to_end"]["p50_ms"]

    # End-to-end CLI using configs/dev.yaml with overridden corpus.messages
    cfg_p = tmp_path / "dev_local.yaml"
    cfg_p.write_text(
        DEV_YAML.read_text(encoding="utf-8").replace(
            "tests/fixtures/toy_org.jsonl", str(TOY_JSONL).replace("\\", "/")
        ),
        encoding="utf-8",
    )
    art = tmp_path / "artifacts"
    (art / "models").mkdir(parents=True)
    (art / "models" / "m1.onnx").write_bytes(b"a" * 1048576)

    out_dir = tmp_path / "bench_out"
    rc = bench_main(
        [
            "--config", str(cfg_p),
            "--default-cfg", str(DEFAULT_YAML),
            "--artifacts", str(art),
            "--warmup", "2",
            "--repeats", "5",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    raw = json.loads((out_dir / "bench_raw.json").read_text(encoding="utf-8"))
    assert raw["timed_queries"] == 5
    assert raw["artifact_sizes_mb"]["m1_onnx_mb"] == 1.0

    df = pd.read_csv(out_dir / "bench_summary.csv")
    assert {"retrieval_total", "end_to_end"} <= set(df["stage"])
    md = (out_dir / "bench_table.md").read_text(encoding="utf-8")
    assert "OrgMemory CPU Deployment Benchmark (#23)" in md
    assert "Targets vs Measured" in md


def test_benchmark_peak_rss_captures_intra_query_spike(monkeypatch, pipe, personas):
    import time

    from orgmemory.deploy import bench_cpu

    state = {"mb": 120.0}
    monkeypatch.setattr(bench_cpu, "_current_rss_mb", lambda: state["mb"])
    monkeypatch.setattr(bench_cpu, "_os_peak_rss_mb", lambda: state["mb"])

    orig_ask = pipe.ask

    def _spiking_ask(query, principal):
        state["mb"] = 275.5  # transient peak only during execution
        try:
            time.sleep(0.015)
            return orig_ask(query, principal)
        finally:
            state["mb"] = 120.0  # freed before ask() returns

    monkeypatch.setattr(pipe, "ask", _spiking_ask)
    res = benchmark_pipeline(pipe, ["West pipeline?"], personas["ceo"], warmup=0, repeats=2)
    assert res["sampled_peak_rss_mb"] == pytest.approx(275.5)
    assert res["peak_rss_mb"] >= 275.5
