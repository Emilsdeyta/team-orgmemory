# OrgMemory `v1.0-final` Release Notes

> **Release status:** Release candidate prepared for Issue #30 from `eldar/v1-final-release`, including the ready PR #113 updates. The `#19` 3-seed test ablation, `#20` error analysis, `#23` CPU benchmark, `#33` access evaluation, and completed blind κ are synced from merged results. Human faithfulness ratings (`#20`) remain pending because the two rater sheets have not been submitted; the key contains only M3 (LoRA), so Qwen2.5-1.5B zero-shot is `Not run` and H3 is `not tested`. `row 10q` was not part of the locked run. Final PDFs are built from these sources; `python scripts/release_check.py --strict` must exit 0 on merged `main` before tagging.

## Highlights

- **Time-aware corporate memory over real mail:** 111,539 cleaned, deduplicated Enron messages (1997–2002) across 30 mailboxes, 89,824 threads, 68,578 groups, and 1,378 mined change announcements.
- **Leakage-free evaluation protocol:** Frozen stratified split (`splits/enron_groups.csv.gz`, SHA-256 `88e713e78475f8035c4385afc8dfdf45a3436c61a7a0d0bd220ae4ce9746cfe9`), post-annotation `split.guard`, 300 annotator-verified questions (50 dev / 250 test) + 40 access traps, completed blind Cohen's κ = `1.0` (`15/15`; gold `13/15`).
- **Headline ablation (`#19`, 3 seeds; merged in PR #102):**
  - `Stale@1` (100 changed test questions, full system vs plain RAG `B2` / heuristic `B3`): `7.0%` vs `18.0%` / `7.3%`
  - `TA@1` / `Recall@5` / `MRR@10`: `45.0%` / `95.4%` / `85.1%`
  - Hypothesis verdicts (`H1`, `H2a`, `H2b`, `H2c`, `H2-NI`, `H3`): `H1`, `H2a`, `H2b`, `H2c`, `H2-NI` = **Rejected**; `H3` = **not tested** (no zero-shot faithfulness baseline; Qwen2.5-1.5B zero-shot `Not run`)
  - `row 10q` paired deployment row: not part of the locked run; on dev, 10 candidates gives MRR@10 `91.67` against `89.2` at 30 candidates
- **Error analysis (`#20`, merged in PR #108):** `127 / 290 = 43.8%` test predictions had errors; top categories: `reranker_confusion` 53 (`41.7%` of errors), `supersedes_or_graph_miss` 27 (`21.3%`), `false_refusal` 19 (`15.0%`), `false_answer_on_unanswerable` 12 (`9.4%`), `temporal_resolver_error` 7 (`5.5%`), `retrieval_miss` 6 (`4.7%`), `trap_answered_from_readable_mail` 3 (`2.4%`, no access leak). Human faithfulness ratings remain pending because no rater sheets are present; the blinded 50-answer key covers only M3 (LoRA), so Qwen2.5-1.5B zero-shot is `Not run` and H3 is `not tested`.
- **Zero-leak participant/role access control (`#33`, merged in PR #112):** Pre-retrieval masking across 6 departments and 8 anonymized demo personas; `0.0 (0 / 40)` trap leak rate and `0` leaks in `1,750` persona re-runs (`0 / 1,790` requests overall). Questions asked as every persona have `19.3%` refusal accuracy; the executive access filter produces `Δ 0.00` on all `250` questions (`250/250` identical rankings).
- **Annotation and graph limitations (`#10`, `#17`):** Cohen's κ is measured on a `15`-question blind overlap (not the planned `60`-item ring), and the planned manual hand-check of `100` supersedes edges was not performed; no manually validated edge precision is claimed.
- **CPU deployment (`row 10q`, ONNX int8 + GGUF Q4_K_M, `#23`, merged in PR #109):** Retrieval p95 = `13.75 s`, TTFT p95 = `n/a (not measured; /ask returns one JSON response)`, full answer p95 = `39.57 s`, API-process peak RSS = `1,878.5 MB` (separate `llama.cpp` server excluded), throughput = `0.044 q/s`, artifact footprint = `1,311.0 MB` (`104.7 + 266.0 + 940.4 MB`), cost = `$3.04 / 1k` queries on `12 vCPU / 7.68 GB RAM`.

## Tagging Commands (run on clean, green `main` only)

```bash
git checkout main; git pull --ff-only origin main
python scripts/release_check.py --strict
python -m ruff check .; pytest -q
git tag -a v1.0-final -m "Release v1.0-final: OrgMemory paper, slides, and reproducible evaluation"
git push origin v1.0-final
```
