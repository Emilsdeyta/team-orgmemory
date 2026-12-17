# Contribution Statement · Orkhan (Role B: Retrieval), draft

> Draft: Orkhan reads and corrects every line before this goes into `contribution_report.pdf`.

**Role:** retrieval baselines, retriever M1, reranker M2, metric tests, leak evaluation, `/summarize`.
**Paper sections:** Experimental Setup, Results · **Slides:** Models & Results · **Review duty:** reviews Role A's PRs; PRs reviewed by Role C.

## 1. Individual contributions

| Issue | What was done | Files | Status |
|---|---|---|---|
| **#5** | Baselines B0–B2: BM25 over chunks, zero-shot dense search with an exact FAISS index, rank fusion. Unreadable chunks are excluded before ranking. BM25 hard negatives for the L1 labels. | `retrieval/{bm25,dense,fusion,chunk_index,negatives}.py` | merged (PRs #48, #51) |
| **#13** | Tests of the metrics and statistics against values worked out by hand; answer rate and Stale@1 among answered questions. The metric code itself was first written by Eldar (PR #45). | `tests/test_metrics_and_stats.py`, `eval/metrics.py` | merged (PR #49) |
| **#14** | M1: bge-base fine-tuned on L1–L3, three seeds, averaged with the zero-shot weights. Dev MRR@10, dense only: 83.9 against 82.4 zero-shot; no gain in the hybrid (87.8 against 88.8). | `retrieval/{train_m1,train_data,average,eval_dev}.py` | merged (PRs #68, #76); test result waits for #19 |
| **#15** | M2 in two variants that differ only in the time words, three seeds each. Dev MRR@10: `m2_time` 90.5, `m2_text` 87.5, zero-shot 89.6 (text) and 89.5 (time words). Found and removed a shortcut in the training windows. | `retrieval/{train_m2,rerank}.py`, `scripts/retrieval.sbatch` | merged (PRs #68, #76). CPU speed measured by Emil (PR #91): over the 200 ms budget, so the deployed row reads 10 candidates; test result waits for #19 |
| **#33** | Leak evaluation: checks the output of every stage with code separate from the pipeline's own index. | `eval/access_eval.py` | code merged (PR #68). Dev run by Emil (PR #91): 0 leaks in 390 questions; final run open |
| **#22** (with Eldar) | int8 export of M1 and M2: CPU thread limit, index reuse, reduced-range weights. Dev R@1 87.5, against 80.0 with plain int8 (seed 42). The export code was written by Eldar (PR #71); Emil put the models in place on the server (PR #91) and quantised M3 (PR #92). | `deploy/export_onnx.py`, `retrieval/{onnx_runtime,dense}.py` | merged (PR #85); row 10q waits for #19 |
| **#25** | `/summarize`: summary by M3 with a check of every sentence, decisions and tasks taken from the text. The PWA screen came with PR #89. | `app/summarize.py` | merged (PR #79); not yet tried with the real M3 on a MeetingBank segment |
| fix | Lenient parsing of recipient lists, so that the corpus rebuild matches the frozen split on current Python versions. | `ingest/enron.py` | merged (PR #50) |

## 2. Shared contributions

- **#10, questions:** 75 items (65 questions, 10 traps), drafted with an LLM and marked `llm-drafted` (PR #58); Emil checked all of them against the source messages (PR #63). In the frozen sets: 11 dev, 51 test, 10 traps. Proposed the rule for marked LLM drafts (PR #55).
- **#10, cross-labels:** the 15 items from Eldar's set were labelled by a language model, not by a person, and are marked so. They are not a human κ pair (PR #80).
- **#27, paper:** Experimental Setup (PR #94, in review); Results follow after #19.
- **#28, slides:** Models & Results (PR #95, in review).
- **Reviews:** 13 PRs approved (#41–#47, #54, #62, #63, #66, #67, #93); changes requested on #78.

## 3. To fill in by Orkhan

- AI assistance used in code, text and slides, as the course policy asks: `[fill in]`
- Days worked, agreed with the team: `[fill in]`
- Test results of #19 and #33: `[TBD]`
