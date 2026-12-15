# Slides · Role A: Problem & Data (#28)

4 slides (≤ 4 bullets each) for the 15-minute figure-driven defence talk (`presentation/presentation.pdf`).
All numbers come strictly from `DATA.md` and `results/enron_stats/*.json`.

---

## Slide 1 · Problem: Outdated Decisions, Access & CPU Constraints

- **Stale-decision error:** Plain RAG retrieves topically similar mail, ranking superseded decisions first (`Stale@1`).
- **Role-scoped access:** Employees only read participated mail; executives read all — filtering *after* generation risks LLM leaks.
- **Zero-leak refusal:** Restricted or pre-decision queries must look identical to `"not found"`.
- **Offline CPU target:** Quantised local execution without external APIs (`~0.4 s` retrieval, `<= 3 s` TTFT, `<= 8 s` full answer).

**Visual / Figure:** Side-by-side pipeline diagram: *Plain RAG (topical match -> stale $2M answer)* vs. *OrgMemory (ACL mask -> hybrid + graph -> M2 time -> resolver -> $1.5M current answer)*, plus a 3-persona access badge (`ceo` vs `legal` vs `trader`).

---

## Slide 2 · Corpus: Enron Cleaning, Threads & Change Candidates

- **Clean deduplicated corpus:** 30 mailboxes (`295,419` files) → **`111,539` messages** (1997–2002; quotes, signatures, spam stripped; keyed by `doc_id`).
- **Reconstructed threads & groups:** Quote matching (`18,882` links, 100% spot-check) + subject fallback (`2,005`) → `89,824` threads, **`68,578` groups**.
- **Why groups are not enough:** Only `4/30` changed decisions stay in one group; `20/30` appear in top-10 TF-IDF neighbours.
- **Change mining (`#9`):** **`1,378` announcements** (`356` with changed values) across `1,273` flagged groups (`62%` / `83%` real-change precision).

**Visual / Figure:** Corpus funnel bar chart (`295,419 files -> 136,326 unique -> 111,539 kept`) next to a compact box showing `4/30` same-group vs `20/30` neighbour recall.

---

## Slide 3 · Experimental Rigour: Stratified Split & Leakage Guard

- **Near-duplicate units:** `7,412` near-duplicate pairs (`cos >= 0.9`) collapse `68,578` groups into **`67,327` split units**.
- **Stratified split (seed 42):** Flagged units **`30 / 15 / 55`** (`train/val/test`), others **`80 / 10 / 10`** → boosts `100`-test-question feasibility (`0.65 -> 0.92`).
- **Split sizes:** `train` `87,153` (`78.1%`) · `val` `11,363` (`10.2%`) · `test` `13,023` (`11.7%`).
- **Post-annotation `split.guard`:** Removes every cited message, thread, group, content neighbour, and near-copy from all `L1–L4` training labels.

**Visual / Figure:** Stratified split stacked bar (`train / val / test` message share vs announcement share: `429 / 188 / 761`) + leakage-guard exclusion ring diagram.

---

## Slide 4 · Evaluation Sets, Access Traps & Real-Text Labels

- **Annotator-verified, blind sets (`#10`):** `50` dev (`20/20/10`) + `250` test (`110/100/40`) across `standard`, `changed`, `unanswerable` — LLM-drafted items are marked and verified by a person (`[TBD]` of 340).
- **Derived gold targets:** Annotators record all `Version(doc_id, date)` pairs; `EvalItem` deterministically derives `gold()`, `stale_ids()`, and `future_ids()`.
- **Access traps & κ:** `40` cross-department trap questions (`leak rate = 0` target) + `60` blind overlap items for Cohen's κ.
- **Training supervision (`#11`):** `L1` quote-linked Q→A + other-group BM25 negatives, `L2` subject→body (`<= |L1|`), `L3` QMSum, `L4` temporal triples.

**Visual / Table:** Compact 4-row question-type table (`standard`, `changed`, `unanswerable`, `trap`) showing counts (`110 / 100 / 40 / 40` test) and target metrics (`Recall@5`, `Stale@1 / TA@1`, `Refusal`, `Leak = 0`).
