# OrgMemory CPU Deployment Benchmark (#23)

- **Hardware:** 12 vCPUs (`Intel64 Family 6 Model 154 Stepping 4, GenuineIntel`), 7.68 GB RAM (Windows-10-10.0.26300-SP0)
- **Corpus / queries:** 111,539 messages · 5 warm-up + 30 timed queries
- **Peak RSS:** 1878.5 MB · **Throughput:** 0.04 QPS · **Est. cost / 1k queries:** $3.0357

## Per-stage Latency (CPU)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) | Max (ms) |
|---|---:|---:|---:|---:|
| `plan` | 2.43 | 98.03 | 31.70 | 213.07 |
| `retrieve` | 3921.80 | 6408.61 | 3822.97 | 7056.85 |
| `expand` | 25.36 | 50.19 | 25.99 | 71.05 |
| `rerank` | 4614.44 | 7738.53 | 4962.60 | 8842.82 |
| `resolve` | 18.66 | 58.58 | 23.24 | 83.26 |
| `answer` | 12721.49 | 27119.17 | 13881.67 | 33438.24 |
| `retrieval_total` | 8823.08 | 13745.32 | 8843.26 | 14779.43 |
| `end_to_end` | 21337.06 | 39567.61 | 22762.92 | 48326.88 |

## Targets vs Measured (PLAN.md)

| Measure | Target | Measured |
|---|---|---|
| Retrieval p95 | ≈ 0.40 s | 13.745 s |
| Time to first token (TTFT p95) | ≤ 3.00 s | n/a (no SSE server) |
| Full answer (p95) | ≤ 8.00 s | 39.568 s |

## Artifact Footprint

| Artifact | Size (MB) |
|---|---:|
| `m1_onnx_mb` | 104.67 |
| `m2_onnx_mb` | 266.01 |
| `m3_gguf_mb` | 940.37 |
| `total_artifacts_mb` | 1311.05 |
