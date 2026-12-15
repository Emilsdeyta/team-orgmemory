# OrgMemory `v1.0-final` Release Notes (Draft)

> **Release status:** Draft prepared for Issue #30. Replace placeholder metrics only after all PRs (`#8`–`#29`, `#32`–`#35`) are merged, `make reproduce` runs once on the frozen test set, and `python scripts/release_check.py --strict` exits 0.

## Highlights

- **Time-aware corporate memory over real mail:** 111,539 cleaned, deduplicated Enron messages (1997–2002) across 30 mailboxes, 89,824 threads, 68,578 groups, and 1,378 mined change announcements.
- **Leakage-free evaluation protocol:** Frozen stratified split (`splits/enron_groups.csv.gz`, SHA-256 `88e713e78475f8035c4385afc8dfdf45a3436c61a7a0d0bd220ae4ce9746cfe9`), post-annotation `split.guard`, 300 annotator-verified questions (50 dev / 250 test) + 40 access traps, blind Cohen's κ = `1.0` (15-item completed overlap).
- **Headline ablation (`make reproduce`, 3 seeds):**
  - `Stale@1` (100 changed test questions): `[TBD]` vs plain RAG `B2` `[TBD]` and heuristic `B3` `[TBD]`
  - `TA@1` / `Recall@5` / `MRR@10`: `[TBD]`
  - Hypothesis verdicts (`H1`, `H2a`, `H2b`, `H2c`, `H2-NI`, `H3`): `[TBD]`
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
