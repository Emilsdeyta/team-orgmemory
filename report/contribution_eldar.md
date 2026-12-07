# Contribution Statement · Eldar (Role A: Data & Evaluation)

**Role:** Data foundation, access metadata, training labels, evaluation harness, ablation, error analysis, CPU benchmark, and release verification.
**Paper sections:** Introduction, Data · **Slides:** Problem & Data · **Review duty:** Reviews Role D's PRs; PRs reviewed by Role B.

---

## 1. Individual Contributions (Role A)

| Issue | Scope & Deliverables | Key Artifacts / Files | Status |
|---|---|---|---|
| **#8** | Defined the JSONL schema for `standard`, `changed`, `unanswerable` (`absent_topic` & `before_first_version`), and `trap` (`TrapItem`) items; wrote bilingual annotation & κ guidelines; built schema, split-leakage, corpus-date, and access validator + CI gate. | `src/orgmemory/labels/eval_items.py`, `docs/ANNOTATION.md`, `tests/test_eval_items.py`, `.github/workflows/ci.yml` | Implemented & tested (`[PR #TBD]`) |
| **#32** | Completed access metadata: added default-deny visibility rules (`email: private`, `meeting: department`, `document: private`) and 8 anonymized demo personas covering all 3 role levels and 6 departments; added `OrgPolicy`, thread/graph access helpers, trap finder, and `messages.jsonl` builder. | `configs/org.yaml`, `src/orgmemory/access.py`, `src/orgmemory/ingest/build_messages.py`, `tests/test_org_policy.py`, `Makefile` | Implemented & tested (`[PR #TBD]`) |
| **guard** | Built the frozen-question leakage guard runner and `DATA.md` stats updater: validates `dev`/`test`/`traps`, executes `split.guard`, asserts zero thread/group/near-dup leakage into remaining train docs, and exports `guarded_doc_ids.txt` + `guard_counts.json`. | `src/orgmemory/ingest/run_guard.py`, `tests/test_run_guard.py`, `Makefile` (`make guard`) | Tooling tested; awaiting frozen `#10` & interim data (`[PR #TBD]`) |
| **#11** | Implemented real-text `L1–L4` label pipeline: `L1` quote-linked Q→A with other-group/non-neighbour BM25 negatives + 200-pair handcheck exporter; `L2` non-generic subject→body capped to `\|L1\|`; `L3` QMSum official train/val chunking; `L4` 7-day temporal triples with word time tags and strict leakage assertion. | `src/orgmemory/labels/{qa_pairs,subject_body,qmsum,temporal,build_labels}.py`, `tests/test_labels_l1_l4.py`, `Makefile` (`make labels`) | Pipeline tested; awaiting `#5` negatives & `guard` execution (`[PR #TBD]`) |
| **#19** | Authored all 12 ablation row configs (`rows 1–11` and `10q`), built the ablation runner (`dev --dry-run` readiness checks, single-run `test --once` lock, 3-seed `mean ± sd`, 10k paired bootstrap CIs, exact McNemar test, §7.4 verdicts, per-question `predictions.jsonl`), and wired `make reproduce`. | `configs/ablation/row_*.yaml`, `src/orgmemory/eval/ablation.py`, `tests/test_ablation.py`, `Makefile` (`make reproduce`) | Harness tested; awaiting `#13–#18`, `#33–#34` (`[PR #TBD]`) |
| **#20** | Implemented §7.5 + stage-level error classifier grouped by `qtype` and cause with percentages, deterministic PII anonymizer for 2–3 examples per category, and 50-answer/system blind human faithfulness sheet generator + Cohen's κ scorer. | `src/orgmemory/eval/errors.py`, `tests/test_errors.py` | Tooling tested; awaiting `#19` row-10 test predictions (`[PR #TBD]`) |
| **#23** | Implemented CPU-only (`CUDA_VISIBLE_DEVICES=""`) benchmark: warm-up + repeated runs, per-stage `p50`/`p95`, live `/ask` SSE TTFT, peak RSS (`psutil`), artifact footprint scan, throughput, cost/1k queries, and paper Markdown/CSV outputs; verified smoke run on `configs/dev.yaml`. | `src/orgmemory/deploy/bench_cpu.py`, `results/bench/README.md`, `tests/test_bench_cpu.py`, `requirements.txt`, `Makefile` (`make bench`) | Smoke-tested on CPU; awaiting `#7` & `#22` artifacts (`[PR #TBD]`) |
| **#30** | Clean-clone reproduction of `make setup && make reproduce`, final run-ID audit, and tagging `v1.0-final`. | `README.md`, `runs/` | Pending final models & `#19` run |

---

## 2. Shared Contributions

- **#10 (Question Sets):** Implemented candidate extraction (`src/orgmemory/labels/candidates.py`) strictly from `val`/`test` units and blind 15-item cross-annotation + Cohen's κ tooling (`src/orgmemory/labels/cross_annotate.py`, `tests/test_candidates_and_cross_annotate.py`). Authored share (`75` dev/test questions + `10` traps + `15` blind cross-labels on Qəşəm's set): *[Pending local interim Enron tables & human annotation]*.
- **#27 (IEEE Paper):** Drafted **Introduction** (`report/sections/01_intro.tex`) and **Data** (`report/sections/02_data.tex`) strictly from verified `DATA.md` and `results/enron_stats/*.json` figures; final `[TBD]` runtime counts (`guard`, `L1–L4`, κ) to be filled after `#10`/`#11`.
- **#28 (Slides):** Drafted 4 Problem & Data slides with figure/table specifications (`presentation/slides_eldar_problem_data.md`).
- **Verification:** Added 32 new unit tests across 7 test modules; full suite passes locally (`python -m pytest -q`: **175 passed**).
