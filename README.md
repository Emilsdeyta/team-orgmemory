# OrgMemory

Time-aware organisational memory for managers: ask a question in a mobile app and get a short answer
built only from the company's e-mail, meetings and documents, with a source on every sentence, and with
outdated decisions told apart from current ones.

DLE-AI-202 Deep Learning Final Project · Track 3 (Industry Product) · AI Academy, Cohort II 2026

**Team:** [team name] · [Surname, Given name] · [Surname, Given name] · [Surname, Given name] · [Surname, Given name]

> Rename this repository to `team-<name>` once the team name is fixed (GitHub keeps a redirect).

## Research question

How much do date information and a knowledge graph reduce the "outdated decision" error of
retrieval-augmented answering, compared with plain RAG?

## Status

| Part | State |
|---|---|
| Enron reader + corpus stats (`make stats`) | works |
| API skeleton (`/health`) + Dockerfile | works |
| BM25 + off-the-shelf RAG end to end | todo (2 Dec) |
| 300-question test set | todo (frozen 5 Dec) |
| M1 retriever, M2 temporal reranker, M3 LoRA summariser, graph | todo (4–10 Dec) |
| PWA, CPU benchmark | todo (10–14 Dec) |
| `make reproduce` (headline numbers) | todo |

## Layout

```
src/orgmemory/
  ingest/      read, clean, date, chunk (Enron, MeetingBank, QMSum)
  labels/      real label pairs + test-set tools
  graph/       NetworkX knowledge graph, "supersedes" edges
  retrieval/   BM25, M1 bi-encoder, M2 temporal reranker, index
  summarize/   M3 Qwen2.5 + LoRA
  eval/        retrieval, temporal, summary metrics, bootstrap CIs
  app/         FastAPI service
  utils/       seeds, config
configs/       one YAML per experiment
scripts/       data download
runs/          exported tracked runs (metrics, config, commit) — see runs/README.md
results/       tables, figures, per-seed CSVs
report/        report.tex + report.pdf (IEEE)
presentation/  presentation.pdf
docs/          app mockup
tests/
```

## Setup

Python 3.11.

```bash
make setup        # or: pip install -r requirements-dev.txt && pip install -e . --no-deps
make test
```

If `python` is not on your PATH, use `make PY=python3 <target>`.

## Data

Nothing is stored in git. See [DATA.md](DATA.md) for sources, licences, sizes and caveats.

```bash
make data         # CMU Enron, May 7 2015 version -> data/raw/enron/maildir  (~1.7 GB download)
make stats        # counts + top 30 mailboxes -> results/enron_stats/
# on Kaggle, with the CSV mirror attached as input:
python -m orgmemory.ingest.enron_stats --csv /kaggle/input/<dataset>/emails.csv --top 30
```

MeetingBank: `datasets.load_dataset("huuuyeah/meetingbank")`. QMSum: `git clone https://github.com/Yale-LILY/QMSum`.

## Run

```bash
make api          # http://localhost:8000/health
make docker && docker run -p 8000:8000 orgmemory
```

## Reproduce the headline result

```bash
make reproduce    # not implemented yet
```

## Before the code freeze (18 Dec, 23:59)

- [ ] `make reproduce` works from a clean checkout
- [ ] `requirements.txt` pinned, tracked runs exported to `runs/`
- [ ] `report/report.pdf`, `presentation/presentation.pdf`, `contribution_report.pdf` in place
- [ ] tag: `git tag v1.0-final && git push origin v1.0-final`
- [ ] repo link at the end of the paper's abstract
