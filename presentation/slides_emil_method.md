# Slides · Role C: Method (#28)

4 slides (≤ 4 bullets each) for the 15-minute figure-driven talk (`presentation/presentation.pdf`).
Numbers come from `DATA.md`; dev numbers are marked as dev, test numbers wait for #19.

---

## Slide 1 · From a question to a time window

- **Corpus clock:** "last month", "still valid" resolve against the last message (2002-06-25), not today.
- **Three intents:** *as-of* (state at a date), *current* (latest state), *history* (how it changed).
- **A date is a reference time only when cued** ("as of", "back in", opening "In March 2001, …"); "the dinner on October 16" stays current.
- **Access first:** the asker's readable set is computed before retrieval and checked after every stage.

**Visual / Figure:** three example questions with their window on a 1997–2002 timeline bar.

---

## Slide 2 · Finding every version of a decision

- **Thread edges:** 89,824 reconstructed reply chains.
- **Supersedes edges:** 3,531 links from change announcements ("moved", "postponed", "revised") to their likely earlier messages.
- **Version chain:** candidates linked to the anchor (group, thread, hint, or matching subject without "RE:/FW:") whose own text, not quotes, matches the question.
- **Why not the group alone:** a later "Thanks, noted" became the current version, and new announcements never joined. Dev: TA@1 46.2 → 57.7, Stale@1 11.5 → 3.8.

**Visual / Figure:** one real chain as a timeline: v1 (Oct 22, Monday 3–4 pm, EB15C1) → v2 (Oct 29, "postponed to Nov 5"), with the as-of and current markers.

---

## Slide 3 · M3: a small model that cites or refuses

- **Qwen2.5-1.5B + LoRA (r 16)**, three seeds, trained on QMSum grounded QA (15% `NOT_FOUND`) and filtered MeetingBank summaries.
- **Sources:** resolver versions first, at most 4 chunks; as-of questions see nothing dated after their window.
- **Citation alignment:** a sentence stays only if its cited chunk holds ≥ 30% of its content words.
- **Dev (65 items, 3 seeds):** 0 answers from a later message; unanswerable refused 86.1 ± 4.8%. Test (row 10, 3 seeds): unanswerable refused 70.8% (80.0 / 70.0 / 62.5), false refusals 24.3 / 11.0 / 7.1%, no leak (#19).

**Visual / Figure:** an answer card: sentence with `[1]`, the cited mail header, and the "changed since" banner.

---

## Slide 4 · Running on a laptop

- **M3 → GGUF Q4_K_M** with llama.cpp: 2,950 MB → 940 MB, served by `llama-server`, same pipeline code on GPU and CPU.
- **Quality after quantisation (L5 val, seed 42):** false refusals 0.042 → 0.010, citation precision 0.871 → 0.805, ROUGE-L 0.225 → 0.234.
- **Latency / memory on CPU (#23):** i5-1235U laptop, full answer p50 21.3 s and p95 39.6 s, M3 alone p50 12.7 s; API process peak 1.9 GB.
- **API:** `/ask` (answer + timeline), `/timeline` (sources before the answer), `/ready`, audit log without question text.

**Visual / Figure:** bar of model sizes (f16 vs Q4) next to the p50 / p95 latency table from #23.
