# Contribution Statement · Emil (Role C: Memory & Answers)

**Role:** Data foundation, chunking, temporal graph, temporal resolver, M3 grounded answerer and its
training data, query planner and API.
**Paper sections:** Related Work, Method · **Slides:** Method (graph, resolver, M3) · **Review duty:**
reviews Role A's PRs.

---

## 1. Individual Contributions

| Issue | Scope & Deliverables | Key Artifacts / Files | Status |
|---|---|---|---|
| **#1, #2, #3, #9** | Data foundation: cleaning and deduplication of 30 mailboxes (111,539 messages), reply links (18,882 by quote match, 2,005 by subject rule), 89,824 threads and 68,578 groups, change-announcement miner (1,378 announcements, 356 with a changed value), near-duplicate split units (67,327) and the frozen stratified split. | `src/orgmemory/ingest/`, `splits/enron_groups.csv.gz`, `DATA.md` | Merged (PR #40) |
| **#4** | Chunk table: ≤256 bge tokens with a `date \| sender \| subject` header; forwarded text with no original in the corpus indexed as extra chunks (191,815 own + 45,897 forwarded = 237,712). | `src/orgmemory/ingest/chunk.py` | Merged (PR #52) |
| **#6** | Calendar planner on the corpus clock: as-of / current / history intent, cue-based reference dates, quarters, seasons, early/mid/late. | `src/orgmemory/query/calendar.py`, `tests/test_planner.py` | Merged (PR #56) |
| **#17, #34** | Temporal graph (thread edges, 3,531 supersedes edges from the miner's hints), access-aware graph expansion. | `src/orgmemory/graph/temporal.py` | Merged (PRs #53, #57); the planned 100-edge manual hand check was not performed, so no manually validated edge precision is claimed (documented limitation) |
| **#16** | Temporal resolver: version chain from own-text matches linked by group, thread, supersedes hint or subject; settings chosen on dev only. Dev (65 items): TA@1 46.2 → 57.7, Stale@1 11.5 → 3.8. | `src/orgmemory/graph/temporal.py`, `DATA.md` ("Resolver") | Merged (PRs #57, #64) |
| **#7, #34, #35** | API on the real pipeline: `/ask` with plan and timeline, `/timeline` without the answerer, `/ready`, personas from `configs/org.yaml`, audit log without question text. | `src/orgmemory/app/api.py`, `src/orgmemory/pipeline.py` | Merged (PR #59) |
| **#12** | M3 training data: L5 grounded QA from QMSum (1,041 train / 226 val, 15% `NOT_FOUND`), L6 filtered MeetingBank summaries (639 / 129). | `src/orgmemory/labels/`, `make l5l6` | Merged (PR #60) |
| **#18** | M3: Qwen2.5-1.5B-Instruct + LoRA (r 16, α 32), three seeds on the Academy GPU; citation alignment (τ = 0.3); as-of questions see only in-window sources; abstain-gate sweep; per-seed adapters for the ablation. | `src/orgmemory/summarize/`, `DATA.md` ("M3 on the Enron dev questions") | Merged (PRs #60, #70, #73, #77, #82); 7B zero-shot reference not run |
| **#22 (M3)** | Seed-42 adapter merged, converted to GGUF and quantised to Q4_K_M with llama.cpp: 2,950 MB (f16) → 940 MB. | `artifacts/current/models/m3.gguf` (not in git), `DATA.md` ("Quantised M3") | Built and scored on L5 val (PR #92): false refusals 0.010 (bf16 0.042), citation precision 0.805 (0.871) |

**Dev numbers for M3** (65 Enron dev items, mean ± sd over seeds 13 / 42 / 2026): answers citing a
message dated after an as-of window 0; unanswerable refused 86.1 ± 4.8%; false refusals
23.9 ± 16.9% (seed 13 is the outlier at 43.4%). L5 val (3 seeds): false refusals 0.061 ± 0.042,
citation precision 0.863 ± 0.027, supported sentences 0.744 ± 0.028. Test numbers (row 10, seeds 13 / 42 / 2026, #19): unanswerable refused 80.0 / 70.0 / 62.5%, false refusals
24.3 / 11.0 / 7.1%, TA@1 45.0 ± 7.0, no leak.

---

## 2. Shared Contributions

- **#10 (Question sets):** 216 draft items (`annotation/drafts/emil.jsonl`) written with LLM assistance from the source messages, validator-checked against the corpus and splits; 15 of them blind-labelled by Eldar (κ = 1.0 on `changed`, 13/15 exact gold), the two gold differences adjudicated via `support_ids` (PRs #54, #61, #65). Reviewed and verified Orxan's 75 drafts (PR #63). This is a 15-question blind overlap, not the planned 60-item ring (documented limitation).
- **#27 (Paper):** Related Work and Method (`report/sections/03_method.tex`, PR #83).
- **#28 (Slides):** Method slides (`presentation/slides_emil_method.md`).
