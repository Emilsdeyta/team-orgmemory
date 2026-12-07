"""CPU-only end-to-end latency, memory, throughput, and deployment benchmark (#23).

Runs strictly on CPU (``CUDA_VISIBLE_DEVICES=""``), executes warm-up queries followed by
timed iterations, records per-stage p50/p95 latency, TTFT (when streaming HTTP/SSE is used),
peak RSS memory, throughput (QPS), model/index sizes, and cost per 1,000 queries.

    python -m orgmemory.deploy.bench_cpu --config configs/ablation/row_10q_deployed.yaml \\
        --artifacts artifacts/current --out-dir results/bench
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import threading
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from orgmemory.access import load_org_policy
from orgmemory.labels.eval_items import load_eval_items
from orgmemory.pipeline import Pipeline, build_pipeline
from orgmemory.schemas import Principal
from orgmemory.utils.config import load_config

DEFAULT_QUERIES = (
    "What is the West pipeline budget?",
    "What is the litigation reserve?",
    "When is the quarterly town hall?",
    "What did finance agree on in the weekly meeting?",
    "Who discussed gas desk positions?",
)

STAGES = ("plan", "retrieve", "expand", "rerank", "resolve", "answer")


@dataclass(frozen=True)
class HardwareInfo:
    cpu_model: str
    cpu_cores: int
    ram_total_gb: float
    platform: str
    python_version: str
    cgroup_cpu_limit: str | None = None
    cgroup_ram_limit_gb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_model": self.cpu_model,
            "cpu_cores": self.cpu_cores,
            "ram_total_gb": self.ram_total_gb,
            "platform": self.platform,
            "python_version": self.python_version,
            "cgroup_cpu_limit": self.cgroup_cpu_limit,
            "cgroup_ram_limit_gb": self.cgroup_ram_limit_gb,
        }


def _read_cgroup_limits() -> tuple[str | None, float | None]:
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    mem_max = Path("/sys/fs/cgroup/memory.max")
    cpu_lim = None
    mem_lim = None
    if cpu_max.exists():
        raw = cpu_max.read_text(encoding="utf-8").strip().split()
        if len(raw) == 2 and raw[0] != "max" and int(raw[1]) > 0:
            cpu_lim = f"{int(raw[0]) / int(raw[1]):.2f} vCPU"
    if mem_max.exists():
        raw_m = mem_max.read_text(encoding="utf-8").strip()
        if raw_m.isdigit():
            mem_lim = round(int(raw_m) / (1024**3), 2)
    return cpu_lim, mem_lim


def collect_hardware_info() -> HardwareInfo:
    """Capture CPU, RAM, OS, and optional container cgroup resource limits."""
    ram_gb = 0.0
    try:
        import psutil

        ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    cpu_lim, mem_lim = _read_cgroup_limits()
    return HardwareInfo(
        cpu_model=platform.processor() or platform.machine() or "unknown",
        cpu_cores=os.cpu_count() or 1,
        ram_total_gb=ram_gb,
        platform=platform.platform(),
        python_version=platform.python_version(),
        cgroup_cpu_limit=cpu_lim,
        cgroup_ram_limit_gb=mem_lim,
    )


def _current_rss_mb() -> float:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    except Exception:
        return 0.0


def _os_peak_rss_mb() -> float:
    """Process high-water mark RSS in MB (Windows ``peak_wset`` / POSIX ``ru_maxrss``)."""
    peak_mb = _current_rss_mb()
    try:
        import psutil

        mi = psutil.Process(os.getpid()).memory_info()
        peak_wset = getattr(mi, "peak_wset", 0)
        if peak_wset:
            peak_mb = max(peak_mb, peak_wset / (1024**2))
    except Exception:
        pass
    try:
        import resource

        maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        divisor = 1024.0**2 if sys.platform == "darwin" else 1024.0
        if maxrss > 0:
            peak_mb = max(peak_mb, maxrss / divisor)
    except Exception:
        pass
    return peak_mb


class _RssSampler:
    """Background daemon polling process RSS to catch transient intra-query memory spikes."""

    def __init__(self, interval_s: float = 0.002) -> None:
        self.interval_s = interval_s
        self.peak_mb = _current_rss_mb()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            rss = _current_rss_mb()
            if rss > self.peak_mb:
                self.peak_mb = rss

    def __enter__(self) -> _RssSampler:
        self.peak_mb = max(self.peak_mb, _current_rss_mb())
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.peak_mb = max(self.peak_mb, _current_rss_mb())


def scan_artifact_sizes(artifacts_dir: Path | None) -> dict[str, float]:
    """Measure model and index sizes (MB) under ``artifacts_dir``."""
    if artifacts_dir is None or not artifacts_dir.exists():
        return {}
    targets = {
        "m1_onnx_mb": artifacts_dir / "models" / "m1.onnx",
        "m2_onnx_mb": artifacts_dir / "models" / "m2.onnx",
        "m3_gguf_mb": artifacts_dir / "models" / "m3.gguf",
        "faiss_index_mb": artifacts_dir / "faiss.index",
        "graph_pkl_mb": artifacts_dir / "graph.pkl",
        "chunks_parquet_mb": artifacts_dir / "chunks.parquet",
        "bm25_dir_mb": artifacts_dir / "bm25",
    }
    sizes: dict[str, float] = {}
    for key, p in targets.items():
        if not p.exists():
            continue
        if p.is_file():
            sizes[key] = round(p.stat().st_size / (1024**2), 2)
        else:
            total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            sizes[key] = round(total / (1024**2), 2)
    if sizes:
        sizes["total_artifacts_mb"] = round(sum(sizes.values()), 2)
    return sizes


def summarize_samples(values_ms: Sequence[float]) -> dict[str, float]:
    """Compute p50, p95, mean, and max in milliseconds."""
    if not values_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(values_ms, dtype=float)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def benchmark_pipeline(
    pipe: Pipeline,
    queries: Sequence[str],
    principal: Principal,
    *,
    warmup: int = 5,
    repeats: int = 30,
    vcpu_hourly_usd: float = 0.04,
    hardware: HardwareInfo | None = None,
    artifact_sizes_mb: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run warm-up + timed CPU repetitions of ``pipe.ask`` and return full benchmark metrics."""
    if not queries:
        raise ValueError("queries must be non-empty")
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    hw = hardware or collect_hardware_info()

    # Warm-up passes (excluded from latency statistics)
    for i in range(warmup):
        pipe.ask(queries[i % len(queries)], principal)

    stage_samples: dict[str, list[float]] = {s: [] for s in STAGES}
    retrieval_samples: list[float] = []
    e2e_samples: list[float] = []

    tracemalloc.start()
    t_wall_start = time.perf_counter()
    try:
        with _RssSampler() as rss_sampler:
            for i in range(repeats):
                q = queries[i % len(queries)]
                t0 = time.perf_counter()
                ans = pipe.ask(q, principal)
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                e2e_samples.append(e2e_ms)

                for st in STAGES:
                    if st in ans.timings_ms:
                        stage_samples[st].append(float(ans.timings_ms[st]))
                ret_ms = sum(
                    float(ans.timings_ms.get(st, 0.0))
                    for st in ("plan", "retrieve", "expand", "rerank")
                )
                retrieval_samples.append(ret_ms)

                rss_now = _current_rss_mb()
                if rss_now > rss_sampler.peak_mb:
                    rss_sampler.peak_mb = rss_now
        total_wall_s = time.perf_counter() - t_wall_start
        _, py_peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    sampled_peak_rss_mb = rss_sampler.peak_mb
    peak_rss_mb = max(sampled_peak_rss_mb, _os_peak_rss_mb())

    stages_summary = {st: summarize_samples(vals) for st, vals in stage_samples.items() if vals}
    retrieval_summary = summarize_samples(retrieval_samples)
    e2e_summary = summarize_samples(e2e_samples)

    qps = repeats / total_wall_s if total_wall_s > 0 else 0.0
    # Cost per 1,000 queries on stated CPU cores at vcpu_hourly_usd
    hours_per_1k = (1000.0 / qps) / 3600.0 if qps > 0 else 0.0
    cost_per_1k_usd = hours_per_1k * hw.cpu_cores * vcpu_hourly_usd

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw.to_dict(),
        "warmup_queries": warmup,
        "timed_queries": repeats,
        "corpus_messages": len(pipe.store),
        "pipeline_stages": pipe.names,
        "stages": stages_summary,
        "retrieval_total": retrieval_summary,
        "end_to_end": e2e_summary,
        "ttft_ms": None,  # populated by benchmark_http_sse when streaming via /ask
        "throughput_qps": round(qps, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "sampled_peak_rss_mb": round(sampled_peak_rss_mb, 2),
        "python_alloc_peak_mb": round(py_peak_bytes / (1024**2), 2),
        "vcpu_hourly_usd": vcpu_hourly_usd,
        "cost_per_1k_queries_usd": round(cost_per_1k_usd, 4),
        "artifact_sizes_mb": dict(artifact_sizes_mb or {}),
    }


def benchmark_http_sse(
    url: str,
    queries: Sequence[str],
    *,
    persona: str = "ceo",
    warmup: int = 2,
    repeats: int = 10,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Measure live /ask SSE TTFT and end-to-end latency against a running CPU API container."""
    import urllib.request

    def _call_one(q: str) -> tuple[float, float]:
        req = urllib.request.Request(
            url,
            data=json.dumps({"question": q}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Persona": persona},
            method="POST",
        )
        t0 = time.perf_counter()
        ttft: float | None = None
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                if raw_line.strip() and ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
        total = (time.perf_counter() - t0) * 1000.0
        return (ttft if ttft is not None else total), total

    for i in range(warmup):
        _call_one(queries[i % len(queries)])

    ttfts: list[float] = []
    totals: list[float] = []
    for i in range(repeats):
        t_first, t_tot = _call_one(queries[i % len(queries)])
        ttfts.append(t_first)
        totals.append(t_tot)
    return {
        "url": url,
        "persona": persona,
        "warmup": warmup,
        "repeats": repeats,
        "ttft": summarize_samples(ttfts),
        "end_to_end": summarize_samples(totals),
    }


def write_bench_outputs(
    report: Mapping[str, Any], out_dir: Path = Path("results/bench")
) -> tuple[Path, Path, Path]:
    """Write ``bench_raw.json``, ``bench_summary.csv``, and ``bench_table.md`` for #27 paper."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_p = out_dir / "bench_raw.json"
    csv_p = out_dir / "bench_summary.csv"
    md_p = out_dir / "bench_table.md"

    raw_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    rows: list[dict[str, Any]] = []
    for st, stats in report["stages"].items():
        rows.append({"stage": st, **stats})
    rows.append({"stage": "retrieval_total", **report["retrieval_total"]})
    rows.append({"stage": "end_to_end", **report["end_to_end"]})

    with open(csv_p, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "p50_ms", "p95_ms", "mean_ms", "max_ms"])
        writer.writeheader()
        writer.writerows(rows)

    hw = report["hardware"]
    ret_p95_s = report["retrieval_total"]["p95_ms"] / 1000.0
    e2e_p95_s = report["end_to_end"]["p95_ms"] / 1000.0
    ttft_info = report.get("ttft_ms")
    ttft_str = (
        f"{ttft_info['p95_ms'] / 1000.0:.2f} s"
        if isinstance(ttft_info, dict)
        else "n/a (no SSE server)"
    )

    md = [
        "# OrgMemory CPU Deployment Benchmark (#23)",
        "",
        f"- **Hardware:** {hw['cpu_cores']} vCPUs (`{hw['cpu_model']}`), "
        f"{hw['ram_total_gb']} GB RAM ({hw['platform']})",
        f"- **Corpus / queries:** {report['corpus_messages']:,} messages · "
        f"{report['warmup_queries']} warm-up + {report['timed_queries']} timed queries",
        f"- **Peak RSS:** {report['peak_rss_mb']:.1f} MB · "
        f"**Throughput:** {report['throughput_qps']:.2f} QPS · "
        f"**Est. cost / 1k queries:** ${report['cost_per_1k_queries_usd']:.4f}",
        "",
        "## Per-stage Latency (CPU)",
        "",
        "| Stage | p50 (ms) | p95 (ms) | Mean (ms) | Max (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['stage']}` | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['mean_ms']:.2f} | {r['max_ms']:.2f} |"
        )
    md += [
        "",
        "## Targets vs Measured (PLAN.md)",
        "",
        "| Measure | Target | Measured |",
        "|---|---|---|",
        f"| Retrieval p95 | ≈ 0.40 s | {ret_p95_s:.3f} s |",
        f"| Time to first token (TTFT p95) | ≤ 3.00 s | {ttft_str} |",
        f"| Full answer (p95) | ≤ 8.00 s | {e2e_p95_s:.3f} s |",
    ]
    if report.get("artifact_sizes_mb"):
        md += ["", "## Artifact Footprint", "", "| Artifact | Size (MB) |", "|---|---:|"]
        for k, v in report["artifact_sizes_mb"].items():
            md.append(f"| `{k}` | {v:.2f} |")

    md_p.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    return raw_p, csv_p, md_p


def _load_queries(questions_path: Path | None) -> list[str]:
    if questions_path is not None and questions_path.exists():
        return [it.question for it in load_eval_items(questions_path)]
    return list(DEFAULT_QUERIES)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/ablation/row_10q_deployed.yaml")
    ap.add_argument("--default-cfg", default="configs/default.yaml")
    ap.add_argument("--questions", help="optional EvalItem JSONL for benchmark queries")
    ap.add_argument("--artifacts", help="optional artifacts/<ver> directory to report sizes")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--vcpu-rate", type=float, default=0.04)
    ap.add_argument("--url", help="optional live /ask SSE endpoint to measure TTFT")
    ap.add_argument("--out-dir", default="results/bench")
    args = ap.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cfg = load_config(args.config, default=args.default_cfg)
    pipe = build_pipeline(cfg)

    personas_raw = cfg.get("personas") or {}
    if not personas_raw and cfg.get("access", {}).get("org") and Path(cfg["access"]["org"]).exists():
        policy = load_org_policy(cfg["access"]["org"])
        exec_p = next(
            (p.to_principal() for p in policy.personas.values() if p.role == "executive"),
            Principal("ceo@enron.com", "executive"),
        )
    else:
        exec_p = next(
            (
                Principal(v["user_id"], v["role"], frozenset(v.get("departments", ())))
                for v in personas_raw.values()
                if v.get("role") == "executive"
            ),
            Principal("ceo@org.test", "executive"),
        )

    queries = _load_queries(Path(args.questions) if args.questions else None)
    art_sizes = scan_artifact_sizes(Path(args.artifacts)) if args.artifacts else {}
    report = benchmark_pipeline(
        pipe,
        queries,
        exec_p,
        warmup=args.warmup,
        repeats=args.repeats,
        vcpu_hourly_usd=args.vcpu_rate,
        artifact_sizes_mb=art_sizes,
    )
    if args.url:
        sse = benchmark_http_sse(args.url, queries, warmup=min(2, args.warmup), repeats=args.repeats)
        report["ttft_ms"] = sse["ttft"]
        report["http_end_to_end"] = sse["end_to_end"]

    write_bench_outputs(report, Path(args.out_dir))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
