# OrgMemory

[![ci](https://github.com/Emilsdeyta/team-orgmemory/actions/workflows/ci.yml/badge.svg)](https://github.com/Emilsdeyta/team-orgmemory/actions/workflows/ci.yml)

**Time-aware organisational memory.** Anyone in the organisation (executive, department head or
employee) asks a question on their phone and gets a short answer built only from the e-mail, meetings
and documents they may read, with a source on every sentence and outdated decisions told apart from
current ones.

DLE-AI-202 Deep Learning final project · Track 3 (Industry Product) · AI Academy, Cohort II 2026

**Project plan** (goal, scope, timeline, risks): [docs/PLAN.md](docs/PLAN.md).

## The problem

Decisions are made in e-mail threads and meetings, and later revised. Standard retrieval-augmented
generation finds what is *similar* to the question, not what was *valid at the time asked*, so a
superseded decision can be presented as the current one: the most damaging error such a system can
make.

## Research question

How much do date information and a temporal document graph reduce the outdated-decision error of
retrieval-augmented answering, compared with plain RAG and with a simple date-sorting heuristic?

## How it works

```mermaid
flowchart LR
  Q["Question"] --> P["QueryPlan<br/>time window · intent"]
  P --> R["Hybrid retrieval<br/>BM25 + M1"]
  R --> G["Graph expansion"]
  G --> M2["M2 rerank"]
  M2 --> T["Temporal resolver"]
  T --> M3["M3 answer<br/>with citations"]
  classDef trained fill:#fdf1e6,stroke:#b4540a,color:#14202b
  class R,M2,M3 trained
```

Every answer is limited to what the asker may read: the executive sees everything, an employee
only the mail they took part in and what is shared with their department or the company; the check
runs before retrieval, so no model ever sees an unreadable text.

Three trained models (orange): **M1** bi-encoder retriever, **M2** time-aware cross-encoder
reranker and **M3** LoRA-tuned answer model, around a deterministic temporal resolver that picks the
version valid at the question's time. Design, data contracts, evaluation protocol and decision log:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Data

Real, public data only; no generated messages or labels; nothing committed (download scripts only). Sources,
licences and statistics: [DATA.md](DATA.md).

| Dataset | Role |
|---|---|
| Enron e-mail (CMU, 2015 release) | main corpus: retrieval, temporal graph, annotator-verified dev/test questions |
| QMSum | query-focused meeting QA with relevant-span labels: retrieval training, grounded answer training |
| MeetingBank | meeting segment summaries: summarisation, second organisation (tenant) |

## Quickstart

Python 3.11.

```bash
make setup     # pinned dependencies + this package (editable)
make test      # unit tests
make data      # Enron archive: ~423 MB download, ~1.7 GB extracted
make stats     # corpus statistics -> results/enron_stats/
make dev       # whole pipeline on the toy corpus -> http://localhost:8000/docs
```

For the live demo flow, see the [demo guide](docs/DEMO.md).

Ask as different people (the same question, answers limited to what each may read):

```bash
curl -s localhost:8000/ask \
  -H "X-Persona: ceo" -H "Content-Type: application/json" \
  -d '{"question": "What is the litigation reserve?"}'      # found
curl -s localhost:8000/ask \
  -H "X-Persona: trader" -H "Content-Type: application/json" \
  -d '{"question": "What is the litigation reserve?"}'      # not found
```

Without `make` (e.g. Windows), run the command listed under each target in the [Makefile](Makefile).
CPU container: `make docker && docker run -p 8000:8000 orgmemory`.

## Reproducing the results

`make reproduce` evaluates every configuration of the ablation table
([docs/ARCHITECTURE.md §7.5](docs/ARCHITECTURE.md#75-ablation-table-make-reproduce)) on the frozen
test set and prints the table; `make artifacts` verifies the local artifact bundle or fetches it when
`ARTIFACTS_URL` is set.

## Repository layout

```
src/orgmemory/
  schemas.py   data contracts shared by all modules
  pipeline.py  stage interfaces and the guarded pipeline (API and evaluation use the same one)
  access.py    who may read what: readable sets, default deny
  store.py     corpus as JSONL messages and chunks
  registry.py  stage -> name -> implementation; each module registers in its components.py
  ingest/      read, clean, date, chunk (Enron, MeetingBank, QMSum)
  labels/      training labels from real data + question-set tools
  graph/       temporal graph, "supersedes" edges, temporal resolver
  query/       QueryPlan: time window against the corpus clock, intent
  retrieval/   BM25, M1, M2, indexes
  summarize/   M3 (Qwen2.5-1.5B + LoRA), citation alignment
  eval/        metrics, paired bootstrap, ablation runner
  app/         FastAPI service behind the PWA
  utils/       seeds, config
configs/       one YAML per experiment; ablation rows are overrides
scripts/       data download
runs/          exported tracked runs (metrics, config, commit)
results/       tables, figures, per-seed CSVs, corpus statistics
report/        IEEE paper (report.tex, report.pdf)
presentation/  slides (presentation.pdf)
docs/          architecture, app mockup
tests/         unit tests
```

## Project management

Roles and files: [docs/WORKPLAN.md](docs/WORKPLAN.md). Work is planned in [milestones](https://github.com/Emilsdeyta/team-orgmemory/milestones) and tracked
in [issues](https://github.com/Emilsdeyta/team-orgmemory/issues), labelled by area, type and
priority. `main` is protected: every change arrives through a pull request approved by another team
member, with CI green. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Ethics

The Enron corpus is real people's mail, released by FERC. Names are replaced by aliases in the demo
and the paper, personal folders are excluded, and access to messages follows their participants. The
system finds decisions and written work commitments; it does not monitor people.

## Acknowledgements

AI assistance used in planning, design review and code is disclosed in the paper's Tools &
Acknowledgements section.
