# Slides · Role B: Models & Results (#28)

4 slides for the 15-minute talk, after Problem & Data. About 4 minutes in all.
Dev numbers come from `results/retrieval_dev/README.md`, test numbers from `results/ablation/` (#19).

---

## Slide 1 · Finding the right message: two stages

- **Stage 1, M1:** BM25 + a fine-tuned bi-encoder (bge-base) search 237,712 chunks; rank fusion keeps 50 messages.
- **Stage 2, M2:** a cross-encoder (bge-reranker-base) reads the question with each of 30 candidates.
- **Access first:** only messages the asker may read are scored. Nothing is filtered afterwards.
- **M1 must find every version of a decision,** so messages of the same group are never its negatives.

**Figure:** funnel `237,712 chunks → 50 messages → 30 reranked → resolver`, with the access mask drawn *before* the first arrow.

**Say:** the first stage is fast and broad; the second is slow and precise. Choosing between versions is not M1's job.

---

## Slide 2 · Does time help? One controlled difference

- **`m2_text` and `m2_time` see the same questions, passages and order.** Only the time words differ.
- **Time as words, not numbers:** `[ref: 25 Jun 2002] [doc: 15 Jun 2000, before ref, >1 year]`.
- **A shortcut we removed:** with the first training windows, the time words alone picked the right message in 98% of the L4 validation questions. With realistic windows: 24% (L1) and 41% (L4); chance is 12.5%.

**Figure:** the same candidate message twice, with and without the tag, going into two identical M2 boxes; below it a bar chart 98 → 24 / 41 with a line at 12.5.

**Say:** without this control we could not claim that time helps. The shortcut would have taught the model the tag and not the text.

---

## Slide 3 · Training made the models worse, and what we did

- **Weak labels hurt:** on 40 dev questions, MRR@10 of `m2_time` fell from 89.5 (zero-shot) to 73.2 after training.
- **Why:** many training "questions" are fragments of e-mails.
- **Fix:** average the weights before and after training, fixed share 0.5, never tuned: `m2_time` 90.5.
- **Honest reading:** one question is 2.5 points. M1 in the hybrid did not improve (88.8 → 87.8).

**Figure:** grouped bars, dev MRR@10, *zero-shot / as trained / averaged*:

| | zero-shot | as trained | averaged |
|---|---:|---:|---:|
| M1, dense only | 82.4 | 74.9 | 83.9 |
| `m2_text` | 89.6 | 67.8 | 87.5 |
| `m2_time` | 89.5 | 73.2 | 90.5 |

**Say:** these are dev numbers, used to choose. The test set answers the question on the next slide.

---

## Slide 4 · Results on the frozen test set

- **Headline, Stale@1 on 100 changed decisions:** plain RAG 18.0 → heuristic 7.3 → full system 7.0. The resolver does the work: without it the full system is at 15.0.
- **Verdicts, rules fixed in advance: none supported.** H1 (M1) rejected the other way: Recall@5 −6.5 (CI −10.5 to −2.9). H2a (time words) Δ 0. H2b (graph) Δ 0. H2c (beats the heuristic) TA@1 45.0 against 45.3, Δ −0.3 (CI −7.0 to +6.3).
- **What the models did add:** M2 lifts MRR@10 from 82.9 to 85.1 and wins back the Recall@5 that M1 lost (95.4).
- **Access:** no unreadable message in any of the 33 test runs (leak 0). The consolidated access evaluation (#33) reports 0 leaks in 1,790 requests (40 traps + 1,750 persona re-runs; leak rate 0.0%).
- **Deployed on a CPU (int8, M2 reads 10 candidates):** retrieval p95 1.8 s on 4 threads (#22); full-system benchmark (#23): retrieval p95 13.75 s, full answer p95 39.57 s, peak RSS 1,878.5 MB (API process), TTFT n/a (not measured; `/ask` returns one JSON response). `row 10q` was not part of the locked run; on dev, 10 candidates gives MRR@10 91.67 against 89.2 at 30 candidates.

**Figure:** Stale@1 of rows 3, 4, 10 and 11 (18.0, 7.3, 7.0, 15.0), mean ± sd over three seeds.

**Say:** a rejected hypothesis stays on the slide. TA@1 moves more between seeds (sd 6 to 9) than between rows, because with seed 13 the answerer answers only about two thirds of the changed questions.

---

## Questions to expect

- **Why negatives only from other groups?** Same-group messages are other versions of the answer. Pushing them away would hide what M2 and the resolver must see.
- **Did the time words help?** No. Rows 9 and 10 differ only in the time words, and they are stale on exactly the same test questions.
- **Why a bi-encoder first?** Its passage vectors are computed once; a cross-encoder would have to read 237,712 chunks per question.
- **Why average the weights?** Training alone lowered dev quality. The mean keeps the zero-shot behaviour. It was adopted after seeing dev, so dev is slightly optimistic.
- **How do you guarantee no leak?** The mask comes before scoring, every stage is checked, and the leak evaluation tests rights with separate code.
- **Is M2 fast enough for a CPU?** Not for our 200 ms budget. In int8 on 4 CPU threads, retrieval with M2 takes 5.4 s (p95) at 30 candidates and 1.8 s at 10. We deploy 10: on dev it is no worse (MRR@10 91.7 against 89.2).
- **Does int8 change the quality?** Plain int8 did: dev R@1 fell to 80.0, against 87.5 for the full models. With a reduced weight range it is 87.5 again (seed 42, 40 questions).
- **Would a small untrained reranker do as well?** On dev, yes: MiniLM-L-12 without our training reaches MRR@10 92.5 (GPU). Forty questions cannot separate it from our M2. It is not a row of the ablation.
