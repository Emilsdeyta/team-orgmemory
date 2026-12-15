# Contribution Statement · Eldar (Role A: Data & Evaluation)

**Role:** Data foundation, access metadata, training labels, evaluation harness, ablation, error analysis, CPU benchmark, and release verification.
**Paper sections:** Introduction, Data · **Slides:** Problem & Data · **Review duty:** Reviews Role D's PRs; PRs reviewed by Role B.

---

## 1. Individual Contributions (Role A)

| Issue | Scope & Deliverables | Key Artifacts / Files | Status |
|---|---|---|---|
| **#8** | Defined the JSONL schema for `standard`, `changed`, `unanswerable` (`absent_topic` & `before_first_version`), and `trap` (`TrapItem`) items; wrote bilingual annotation & κ guidelines; built schema, split-leakage, corpus-date, and access validator + CI gate. | `src/orgmemory/labels/eval_items.py`, `docs/ANNOTATION.md`, `tests/test_eval_items.py`, `.github/workflows/ci.yml` | Implemented & tested (PR #41) |
| **#32** | Completed access metadata: added default-deny visibility rules (`email: private`, `meeting: department`, `document: private`) and 8 anonymized demo personas covering all 3 role levels and 6 departments; added `OrgPolicy`, thread/graph access helpers, trap finder, and `messages.jsonl` builder. | `configs/org.yaml`, `src/orgmemory/access.py`, `src/orgmemory/ingest/build_messages.py`, `tests/test_org_policy.py`, `Makefile` | Implemented & tested (PR #42) |
| **guard** | Built the frozen-question leakage guard runner and `DATA.md` stats updater: validates `dev`/`test`/`traps`, executes `split.guard`, asserts zero thread/group/near-dup leakage into remaining train docs, and exports `guarded_doc_ids.txt` + `guard_counts.json`. | `src/orgmemory/ingest/run_guard.py`, `tests/test_run_guard.py`, `Makefile` (`make guard`) | Implemented & executed (PR #66): 513 cited `doc_id`s → 6,674 guarded messages; **4,468 / 87,153 train messages removed (5.13%**, 3,762 groups, 4,154 threads), 82,685 remain; leakage checks passed |
| **#11** | Implemented real-text `L1–L4` label pipeline: `L1` quote-linked Q→A with other-group/non-neighbour BM25 negatives + 200-pair handcheck exporter; `L2` non-generic subject→body capped to `\|L1\|`; `L3` QMSum official train/val chunking; `L4` 7-day temporal triples with word time tags and strict leakage assertion. | `src/orgmemory/labels/{qa_pairs,subject_body,qmsum,temporal,build_labels}.py`, `tests/test_labels_l1_l4.py`, `Makefile` (`make labels`) | Implemented & executed (PR #67): train **L1 = 3,836, L2 = 3,836, L3 = 0** (QMSum raw data unavailable locally), **L4 = 1,912** (val 493/493/0/250); L1 handcheck **66.0% strict / 72.1%** excluding can't-tell; leakage checks passed |
| **#19** | Authored all 12 ablation row configs (`rows 1–11` and `10q`), built the ablation runner (`dev --dry-run` readiness checks, single-run `test --once` lock, 3-seed `mean ± sd`, 10k paired bootstrap CIs, exact McNemar test, §7.4 verdicts, per-question `predictions.jsonl`), and wired `make reproduce`. | `configs/ablation/row_*.yaml`, `src/orgmemory/eval/ablation.py`, `tests/test_ablation.py`, `Makefile` (`make reproduce`) | Harness tested; awaiting `#13–#18`, `#33–#34` (PR #45) |
| **#20** | Implemented §7.5 + stage-level error classifier grouped by `qtype` and cause with percentages, deterministic PII anonymizer for 2–3 examples per category, and 50-answer/system blind human faithfulness sheet generator + Cohen's κ scorer. | `src/orgmemory/eval/errors.py`, `tests/test_errors.py` | Tooling tested; awaiting `#19` row-10 test predictions (PR #46) |
| **#23** | Implemented CPU-only (`CUDA_VISIBLE_DEVICES=""`) benchmark: warm-up + repeated runs, per-stage `p50`/`p95`, live `/ask` SSE TTFT, peak RSS (`psutil`), artifact footprint scan, throughput, cost/1k queries, and paper Markdown/CSV outputs; verified smoke run on `configs/dev.yaml`. | `src/orgmemory/deploy/bench_cpu.py`, `results/bench/README.md`, `tests/test_bench_cpu.py`, `requirements.txt`, `Makefile` (`make bench`) | Smoke-tested on CPU; awaiting `#7` & `#22` artifacts (PR #46) |
| **#30** | Clean-clone reproduction of `make setup && make reproduce`, final run-ID audit, and tagging `v1.0-final`. | `README.md`, `runs/` | Pending final models & `#19` run |

---

## 2. Shared Contributions

- **#10 (Question Sets):** Implemented candidate extraction (`src/orgmemory/labels/candidates.py`) strictly from `val`/`test` units and blind 15-item cross-annotation + Cohen's κ tooling (`src/orgmemory/labels/cross_annotate.py`, `tests/test_candidates_and_cross_annotate.py`). Authored share (`75` dev/test questions + `10` traps + `15` blind cross-labels on Emil's set); blind overlap gives **κ = 1.0** on `changed` (15/15) and **13/15 = 86.7%** exact `gold()` `doc_id` agreement.
- **#27 (IEEE Paper):** Drafted **Introduction** (`report/sections/01_intro.tex`) and **Data** (`report/sections/02_data.tex`) strictly from verified `DATA.md` and `results/enron_stats/*.json` figures; filled confirmed Data counts: **237,712 chunks**, guard **6,674 / 4,468 = 5.13%**, **L1 = 3,836**, **L2 = 3,836**, **L3 = 0** (QMSum unavailable locally), **L4 = 1,912**, L1 handcheck **66.0% / 72.1%**, **κ = 1.0** (gold exact 13/15), **L5 = 1,041 train / 226 val**, **L6 = 639 train / 129 val**. Only `#19`, `#20`, `#23` result metrics remain `[TBD]`.
- **#28 (Slides):** Drafted 4 Problem & Data slides with figure/table specifications (`presentation/slides_eldar_problem_data.md`); updated Slide 2–4 with verified chunks, guard, κ, and `L1–L6` counts.
- **Verification:** Added 38 new unit tests across 10 test modules; full suite passes locally (`python -m pytest -q`: **324 passed**).
