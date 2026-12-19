# OrgMemory

[![ci](https://github.com/Emilsdeyta/team-orgmemory/actions/workflows/ci.yml/badge.svg)](https://github.com/Emilsdeyta/team-orgmemory/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue)
[![paper](https://img.shields.io/badge/paper-PDF-b31b1b)](report/report.pdf)
![runs offline](https://img.shields.io/badge/inference-CPU%20%C2%B7%20offline-2a9d8f)

**Time-aware, access-controlled question answering over organisational e-mail.**

Ask a question such as *"When is the Associates PRC meeting?"* and OrgMemory gives a short answer. Each sentence cites the message it comes from (a sentence no source supports keeps no citation, and the interface flags it), the answer says whether the decision changed later, and it uses only mail the asker is allowed to read. Everything runs offline on a CPU.

[Paper](report/report.pdf) · [Slides](presentation/presentation.pdf) · [Demo](docs/DEMO.md) · [Architecture](docs/ARCHITECTURE.md) · [Data](DATA.md) · [Plan](docs/PLAN.md)

DLE-AI-202 Deep Learning, Track 3 (Industry Product), AI Academy Cohort II 2026.

![OrgMemory answering an as-of question with its version timeline](presentation/cover.png)

---

## Why this exists

Decisions are made in e-mail and revised later, often under a new subject and by a different person. A standard RAG system ranks messages by similarity to the question. The original announcement usually states the decision in full, so it tends to beat the shorter correction that replaced it. The assistant then presents an outdated decision as current, and the citation makes it look trustworthy.

We call this the **outdated-decision error** and measure it as **Stale@1**: the share of changed decisions answered with a version older than the one valid at the asked time.

> **Research question.** How much do explicit dates and a temporal document graph reduce the outdated-decision error, compared with plain RAG and with a simple date-based heuristic?

## Results at a glance

One locked run on 250 frozen test questions, 11 configurations, 3 seeds (13, 42, 2026). Full tables are in the [paper](report/report.pdf) and in [`results/ablation/`](results/ablation/).

| System | Recall@5 | TA@1 | Stale@1 ↓ | Leak |
|---|---:|---:|---:|---:|
| BM25 | 95.7 | 42.3 | 22.7 | 0.0 |
| Dense, zero-shot | 90.5 | 37.3 | 17.0 | 0.0 |
| Plain RAG (hybrid) | 93.8 | 43.3 | 18.0 | 0.0 |
| **Plain RAG + temporal resolver** (untrained) | 93.8 | 45.3 | **7.3** | 0.0 |
| **Full system** | 95.4 | 45.0 | **7.0** | 0.0 |
| Full system without resolver | 95.4 | 41.3 | 15.0 | 0.0 |

*Mean over seeds, percentages. Stale@1 and TA@1 over 100 changed decisions, Recall@5 over 210 answerable questions, leak rate over 40 access traps.*

What we learned:

- **The temporal resolver accounts for the drop in stale answers.** It cut Stale@1 from 17.0 to 22.7 percent for plain retrieval to about 7 percent, without refusing more often. This finding is exploratory: it was not pre-registered and has no confidence interval.
- **The learned temporal parts did not add to it.** None of the five pre-registered hypotheses we tested was confirmed. Fine-tuning the retriever lost 6.5 points of Recall@5. Time words in the reranker and graph expansion did not change which version was picked. The untrained baseline matched the full system.
- **Access control held everywhere.** We saw no leak in 1,320 trap responses across all runs, and none in 1,790 requests of a separate access evaluation. For the executive, who may read everything, results are unchanged with the filter on.
- **Most remaining errors are about ranking, not search.** Reranker confusion and missing version links make up 63.0 percent of errors, retrieval misses only 4.7 percent.

Our practical recommendation is to start with explicit version handling and strict access rules, and to add learned temporal components only when they beat that baseline on held-out questions.

## How it works

```mermaid
flowchart LR
  Q["Question<br/>+ asker"] --> P["Planner<br/>time window · intent"]
  P --> A["Readable set<br/>access policy"]
  A --> R["Hybrid retrieval<br/>BM25 + M1"]
  R --> G["Graph expansion<br/>threads · supersedes"]
  G --> M2["M2 rerank<br/>date as words"]
  M2 --> T["Temporal resolver<br/>as-of · current"]
  T --> M3["M3 answer<br/>citations or NOT_FOUND"]
  classDef trained fill:#fdf1e6,stroke:#b4540a,color:#14202b
  classDef guard fill:#fdecea,stroke:#c0392b,color:#14202b
  class R,M2,M3 trained
  class A guard
```

| Stage | What it does |
|---|---|
| **Planner** | Maps the question to a time window and an intent (as-of, current, history) using a corpus clock set to 25 June 2002. |
| **Access** | Turns the asker into the set of messages they may read. Rights apply *before* retrieval, so no model sees text the asker cannot read. A guard rechecks the output of every stage. |
| **M1 + BM25** | Hybrid retrieval with reciprocal rank fusion. The bi-encoder is bge-base-en-v1.5 fine-tuned on real e-mail and meeting labels. |
| **Graph** | Adds thread neighbours and mined "supersedes" links to related earlier versions. |
| **M2** | Cross-encoder reranker (bge-reranker-base). One variant reads the date relation as words, e.g. `[doc: 15 Jun 2000, before ref, >1 year]`. A control variant does not. |
| **Resolver** | Rule-based. Builds the version chain, picks the version valid at the asked date, and raises a change flag when a newer version exists. |
| **M3** | Qwen2.5-1.5B-Instruct with a LoRA adapter. Writes sentences with `[n]` citations, or `NOT_FOUND`. A citation is kept only when the cited chunk supports the sentence; a sentence left without one is flagged in the interface. |

Every stage is selected by name in one YAML file. The API and the evaluation harness build the same pipeline object, so the product and the evaluated system differ only by a config diff. Design notes and the decision log are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quickstart

Requires Python 3.11.

```bash
git clone https://github.com/Emilsdeyta/team-orgmemory.git
cd team-orgmemory
make setup     # pinned dependencies, package in editable mode
make test      # unit tests
make dev       # API on a small toy corpus -> http://localhost:8000/docs
```

Ask the same question as two different personas. The persona header is accepted only in the development config.

```bash
curl -s localhost:8000/ask -H "X-Persona: ceo" -H "Content-Type: application/json" \
     -d '{"question": "What is the litigation reserve?"}'   # answered
curl -s localhost:8000/ask -H "X-Persona: trader" -H "Content-Type: application/json" \
     -d '{"question": "What is the litigation reserve?"}'   # not found, same shape as a true miss
```

Without `make` (for example on Windows), run the command listed under each target in the [Makefile](Makefile).

## Offline deployment

The deployed system keeps the stages of the full system and swaps in quantised models: M1 and M2 as ONNX int8, M3 as GGUF Q4_K_M served by llama.cpp.

```bash
make artifacts           # verify the checksummed models in artifacts/ (downloads them only when ARTIFACTS_URL is set)
docker compose up        # API on :8000, llama.cpp server on :8080
```

Measured on a laptop with an Intel Core i5-1235U, 7.7 GB RAM and no GPU (30 timed dev questions):

| | p50 | p95 |
|---|---:|---:|
| Retrieval | 8.8 s | 13.7 s |
| End to end | 21.3 s | 39.6 s |

The models take 1.3 GB on disk and the API process peaks at 1.9 GB of memory. This is fine for a demo and for asynchronous use, but too slow for comfortable interactive use on a laptop CPU. Details are in [`results/bench/`](results/bench/).

The interface is a React progressive web app served by the API, in Azerbaijani and English. It shows numbered citations, a banner when a decision changed, a version timeline, and a date picker for asking about a past date.

## Data

We use only real, public text. Nothing is committed; scripts download the sources. Licences and statistics are in [`DATA.md`](DATA.md).

| Dataset | Used for |
|---|---|
| Enron e-mail (CMU, May 2015 release) | Main corpus: retrieval, temporal graph, evaluation questions |
| QMSum | Retrieval training and grounded-answer training |
| MeetingBank | Summaries for answer training |

From the 30 most active mailboxes we keep **111,539** deduplicated messages (1997 to 2002). We rebuild **89,824** threads from quoted text, since the archive has no reply headers, and index them as **237,712** chunks.

```bash
make data      # Enron archive, about 423 MB download, 1.7 GB extracted
make stats     # corpus statistics -> results/enron_stats/
```

## Evaluation

| Set | Standard | Changed | Unanswerable | Total |
|---|---:|---:|---:|---:|
| Dev | 20 | 20 | 10 | 50 |
| Test | 110 | 100 | 40 | 250 |
| Access traps | | | | 40 |

The protocol is designed so the numbers can be trusted:

- **Split by related conversations.** Threads that share a subject and a participant, or contain near-duplicate messages, always land on the same side of the split.
- **Leakage guard.** After the question sets were frozen, every cited message was removed from training data together with its thread, group and near duplicates (4,468 training messages, 5.13 percent).
- **Pre-registered verdicts.** Hypotheses and verdict rules were written before any model was trained.
- **One locked test run.** All 11 rows and 3 seeds ran in one job at commit `fd333ac`. A lock file refuses a second run.
- **Statistics.** Paired bootstrap (10,000 resamples, 95 percent intervals) and exact McNemar tests.

Questions were drafted from the source messages, partly with a language model, and every item was checked by an annotator against those messages. A blind second annotation of 15 items agreed on every "changed" label (Cohen's kappa 1.0).

## Reproducing the results

```bash
make reproduce   # evaluates every ablation row on the frozen test set
make tables      # regenerates the LaTeX tables in report/generated/ from results/
```

`make reproduce` honours the test lock. The recorded run is in [`results/ablation/`](results/ablation/). Every number in the paper maps to a file:

| Topic | Location |
|---|---|
| Corpus statistics | [`results/enron_stats/`](results/enron_stats/), [`DATA.md`](DATA.md) |
| Ablation, per seed | [`results/ablation/ablation_per_seed.csv`](results/ablation/ablation_per_seed.csv) |
| Hypothesis verdicts | [`results/ablation/verdicts.json`](results/ablation/verdicts.json) |
| Error analysis | [`results/errors/`](results/errors/) |
| Access evaluation | [`results/access/`](results/access/) |
| CPU benchmark | [`results/bench/`](results/bench/) |

## Repository layout

```
src/orgmemory/
  schemas.py     data contracts shared by all modules
  pipeline.py    stage interfaces and the guarded pipeline (API and evaluation share it)
  access.py      readable sets, default deny
  registry.py    stage -> name -> implementation
  ingest/        read, clean, date and chunk Enron, QMSum, MeetingBank
  labels/        training labels and question-set tools
  graph/         threads, supersedes edges, temporal resolver
  query/         planner: time window and intent
  retrieval/     BM25, M1, M2, indexes
  summarize/     M3 answerer and citation alignment
  eval/          metrics, bootstrap, ablation runner
  app/           FastAPI service and PWA
configs/         one YAML per experiment; ablation rows are overrides
results/         tables, per-seed CSVs, statistics
report/          IEEE paper
presentation/    slides
docs/            architecture, plan, workplan
tests/           unit tests
```

## Limitations

- One company, 30 mailboxes, English only.
- 100 changed decisions are too few to separate differences of a few points.
- The resolver result is exploratory.
- Answer faithfulness was not rated by humans, so it is not reported.
- Restricted users often get an answer from other readable mail instead of a clear "not found".
- A full answer takes about 40 s at p95 on a laptop CPU.
- Enron is part of public pretraining data, so base models may have seen it.

## Team

| | Area |
|---|---|
| **Eldar Samedov** | Data and evaluation: ingestion, threads, split and leakage guard, evaluation harness, statistics |
| **Orkhan Nuriyev** | Retrieval: BM25 and dense baselines, M1 and M2 training, hybrid search |
| **Emil Memmedov** | Memory and answers: planner, temporal resolver, M3, quantisation, test and access runs |
| **Gasham Huseynli** | Product: API, web app, personas, audit log, offline demo |

Roles and ownership are described in [`docs/WORKPLAN.md`](docs/WORKPLAN.md). Work is tracked in [milestones](https://github.com/Emilsdeyta/team-orgmemory/milestones) and [issues](https://github.com/Emilsdeyta/team-orgmemory/issues). `main` is protected: every change goes through a reviewed pull request with green CI. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Citation

```bibtex
@misc{orgmemory2026,
  title  = {OrgMemory: Time-Aware Retrieval-Augmented Answering over Organisational E-mail},
  author = {Huseynli, Gasham and Memmedov, Emil and Nuriyev, Orkhan and Samedov, Eldar},
  year   = {2026},
  note   = {AI Academy, DLE-AI-202 final project},
  url    = {https://github.com/Emilsdeyta/team-orgmemory}
}
```

## Ethics

The Enron corpus is the mail of real people, released publicly by the US Federal Energy Regulatory Commission. The demo and the paper use roles and personas, not names. Private and personal folders are excluded, and access follows each message's participants. The audit log does not store question text by default, and all models run locally. OrgMemory finds decisions and work commitments. It is not a tool for monitoring people.

## Acknowledgements

We thank the AI Academy for the A100 GPU time used for training and evaluation. AI assistants helped with code, planning and writing. This is disclosed in the paper's Tools and Acknowledgements section, and the team takes responsibility for all content.
