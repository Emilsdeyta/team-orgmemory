# OrgMemory `v1.0-final` Release Notes (Draft)

> **Release status:** Draft prepared for Issue #30. The `#19` 3-seed test ablation and completed blind κ are synced from merged results; remaining `[TBD]` metrics (`#20`, `#23`, `#33`, and `H3`) are filled only after their runs complete, all PRs (`#8`–`#29`, `#32`–`#35`) are merged, and `python scripts/release_check.py --strict` exits 0.

## Highlights

- **Time-aware corporate memory over real mail:** 111,539 cleaned, deduplicated Enron messages (1997–2002) across 30 mailboxes, 89,824 threads, 68,578 groups, and 1,378 mined change announcements.
- **Leakage-free evaluation protocol:** Frozen stratified split (`splits/enron_groups.csv.gz`, SHA-256 `88e713e78475f8035c4385afc8dfdf45a3436c61a7a0d0bd220ae4ce9746cfe9`), post-annotation `split.guard`, 300 annotator-verified questions (50 dev / 250 test) + 40 access traps, completed blind Cohen's κ = `1.0` (`15/15`; gold `13/15`).
- **Headline ablation (`#19`, 3 seeds; merged in PR #102):**
  - `Stale@1` (100 changed test questions, full system vs plain RAG `B2` / heuristic `B3`): `7.0%` vs `18.0%` / `7.3%`
  - `TA@1` / `Recall@5` / `MRR@10`: `45.0%` / `95.4%` / `85.1%`
  - Hypothesis verdicts (`H1`, `H2a`, `H2b`, `H2c`, `H2-NI`, `H3`): `H1`, `H2a`, `H2b`, `H2c`, `H2-NI` = **Rejected**; `H3` = `[TBD]`
  - `row 10q` paired deployment row: `[TBD]`
- **Zero-leak participant/role access control:** Pre-retrieval masking across 6 departments and 8 anonymized demo personas; leak rate on 40 traps + persona re-runs = `[TBD]`.
- **CPU deployment (`row 10q`, ONNX int8 + GGUF Q4_K_M):** Retrieval p95 = `[TBD]` s, TTFT p95 = `[TBD]` s, full answer p95 = `[TBD]` s, peak RSS = `[TBD]` MB.

## Tagging Commands (run on clean, green `main` only)

```bash
git checkout main && git pull --ff-only
python scripts/release_check.py --strict
pytest -q && ruff check .
git tag -a v1.0-final -m "Release v1.0-final: OrgMemory paper, slides, and reproducible evaluation"
git push origin v1.0-final
```
