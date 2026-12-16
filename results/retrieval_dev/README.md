# Retrieval on the dev questions (#14, #15)

Output of `python -m orgmemory.retrieval.eval_dev` on the 40 answerable questions of the frozen
`questions/dev.jsonl`, asked as the executive. One question is 2.5 points, so differences of one or two
questions are noise. The test questions were not used. M1 and M2 rows are means over the seeds 13, 42 and 2026.

## M1, stage 1

| Encoder | dense R@1 | dense R@5 | dense R@10 | dense MRR@10 | hybrid R@1 | hybrid MRR@10 |
|---|---|---|---|---|---|---|
| none (BM25) | 80.0 | 95.0 | 97.5 | 86.7 | | |
| zero-shot bge-base | 72.5 | 95.0 | 100 | 82.4 | 80.0 | 88.8 |
| M1 as trained | 65.8 | 86.7 | 91.7 | 74.9 | 72.5 (seed 42) | 83.8 (seed 42) |
| **M1 averaged** | 77.5 | 92.5 | 95.0 | 83.9 | 80.0 | 87.8 |

## M2, first 30 hits of the zero-shot hybrid reranked

| Reranker | R@1 | R@5 | R@10 | MRR@10 | R@1, changed decisions |
|---|---|---|---|---|---|
| none | 80.0 | 100 | 100 | 88.8 | 70.0 |
| zero-shot bge-reranker-base, text | 82.5 | 100 | 100 | 89.6 | 75.0 |
| zero-shot bge-reranker-base, time words | 82.5 | 97.5 | 100 | 89.5 | 75.0 |
| `m2_text` as trained | 47.5 | 94.2 | 99.2 | 67.8 | 36.7 |
| `m2_time` as trained | 59.2 | 94.2 | 98.3 | 73.2 | 51.7 |
| `m2_text` averaged | 80.8 | 93.3 | 100 | 87.5 | 70.0 |
| **`m2_time` averaged** | 86.7 | 97.5 | 99.2 | 90.5 | 78.3 |

## How the settings were chosen

- **M1 sweep, seed 42, dense MRR@10:** batch 512 and 2 epochs 70.4; 128 and 2 epochs 74.0; 128 and 1 epoch
  74.3. All are below zero-shot.
- **Why training hurts, seed 42:** L1 alone 64.0, L1 + L2 77.3, L3 alone 79.5, all sets with lr 5e-6 78.2.
  The L1 queries are pieces of e-mails and do the most harm, although the score on L1 val goes up.
- **Last round, seed 42:** only the 662 L1 queries that are full questions, lr 5e-6: 80.0. The trained
  weights averaged with the zero-shot weights: 84.2. The rule, set before the round, was the highest dense MRR@10.
- **Averaging** (`orgmemory.retrieval.average`) uses the fixed share 0.5 for M1 and for both M2 variants. The
  share was not tuned.

These choices were made on the same 40 questions, so the dev numbers of the averaged models are slightly
optimistic; the comparison that counts is the ablation on the test questions. Averaged M1 equals the
zero-shot encoder within the noise. Averaged `m2_time` is above `m2_text` for every seed and one or two
questions above the zero-shot reranker.
