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

## Deployed models on CPU (#22)

Seed 42 only, the same 40 answerable dev questions, measured on the team server's CPU (AMD EPYC 7763,
4 threads, no AVX-512 VNNI) with onnxruntime. Latency is per question, retrieval included; the M2
share is the row's p95 minus the hybrid row's p95 (61.8 ms).

**int8 export of M1 and M2** (job 210). `reduce` (`reduce_range=True`) is the one in
`artifacts/current/models`; `chan_reduce` stays closer to the full model (cosine 0.98 / 0.99 against
0.86 / 0.88) and is one question behind it, so the two are equivalent on this set.

| int8 method | dense R@1 | dense MRR@10 | hybrid R@1 | hybrid MRR@10 | hybrid + M2 R@1 | hybrid + M2 MRR@10 |
|---|---|---|---|---|---|---|
| plain | 72.5 | 80.29 | 80.0 | 88.12 | 80.0 | 86.88 |
| **reduce** | 72.5 | 82.38 | 80.0 | 88.33 | **87.5** | **91.96** |
| chan | 0.0 | 0.0 | 65.0 | 76.11 | 87.5 | 92.08 |
| chan_reduce | 75.0 | 82.17 | 77.5 | 86.54 | 85.0 | 91.04 |

**How many candidates M2 scores** (job 219, `reduce` models):

| M2 candidates | R@1 | MRR@10 | R@1, changed | p95 (ms) | M2 share (ms) |
|---|---|---|---|---|---|
| none (hybrid) | 80.0 | 87.79 | 80.0 | 61.8 | 0 |
| 30 | 82.5 | 89.17 | 75.0 | 5,353.0 | 5,291 |
| 20 | 80.0 | 89.25 | 70.0 | 3,539.9 | 3,478 |
| **10** | 85.0 | 91.67 | 75.0 | 1,839.1 | 1,777 |
| 5 | 85.0 | 91.67 | 75.0 | 972.4 | 911 |

- No setting fits a 200 ms M2 budget on this CPU; an int8 MiniLM-L-12 cross-encoder needs 375 ms even at
  5 candidates, so the model stays.
- The deployed row (`row_10q_deployed.yaml`) scores 10 candidates. At 30, M2 alone (5.3 s) is over the
  3 s first-token target; at 10 it takes 1.8 s and leaves room for the rest, which the CPU benchmark
  (#23) measures. 10 still covers a right message ranked 6–10 by the hybrid, which 5 would drop.
  The research rows keep 30.
- The untrained `cross-encoder/ms-marco-MiniLM-L-12-v2` reaches R@1 87.5, MRR@10 92.5 (changed 85.0)
  on the GPU at every candidate count: as good as the trained M2 on these 40 questions.

