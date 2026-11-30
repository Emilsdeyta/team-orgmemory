# Contributing

The contribution report is checked against Git history, so these rules protect everyone.

## Workflow

1. **Pick an issue** from the current milestone and assign yourself. Split an issue before starting
   if it is more than a few days of work.
2. **Branch** from `main`: `<name>/<topic>`, e.g. `aysel/enron-threads`.
3. **Commit as yourself**: `git config user.name "<your real name>"` and
   `git config user.email <the e-mail of your GitHub account>`; otherwise the commits do not count
   as yours. Small, frequent commits; nothing dumped at the end.
4. **Open a pull request** early (a draft is fine), fill in the template and link the issue with
   `Closes #N`.
5. **Review.** `main` is protected: a pull request merges only with one approval from another
   member and green CI, and this applies to the repository owner too. Ask a reviewer from another
   module, so the whole team can explain the whole system at the defence.
6. **Merge with a merge commit**, so every author's commits stay visible in the history.

## Commit messages

`type(area): summary`, imperative mood.

- types: `feat`, `fix`, `exp` (experiment), `data`, `docs`, `test`, `chore`
- areas: `ingest`, `labels`, `graph`, `query`, `retrieval`, `summarize`, `eval`, `app`, `deploy`

Example: `feat(retrieval): bm25s baseline over chunks`.

## Labels

| Label | Meaning |
|---|---|
| `area: data`, `area: retrieval`, `area: graph-summary`, `area: product`, `area: eval` | owning module |
| `type: feature`, `type: experiment`, `type: annotation`, `type: docs`, `type: infra`, `type: bug` | kind of work |
| `priority: P0` / `P1` / `P2` | must ship / should ship / stretch ([ARCHITECTURE.md §9](docs/ARCHITECTURE.md#9-scope-and-critical-path)) |

## Modules

| Module | Scope | Main outputs |
|---|---|---|
| Data | ingest, cleaning, threads and groups, split, training labels, annotation tooling | messages, chunks, frozen split, labels, DATA.md |
| Retrieval | BM25, M1, M2, temporal resolver, indexes | baselines B0–B3, checkpoints, ablation rows |
| Graph + Summary | temporal graph, supersedes edges, change mining, M3, citation alignment | graph, M3 adapter, faithfulness results |
| Product | QueryPlan, pipeline, API, PWA, Docker, ONNX/GGUF, CPU benchmark | live demo, deployment note |
| Evaluation (shared, led by Data) | metrics, paired bootstrap, ablation runner, error analysis | result tables, `make reproduce` |

Every member writes dev/test questions and the paper sections for their module.

## Rules

- **Never commit** data, checkpoints, `kaggle.json`, `.env` or tokens; `.gitignore` covers the
  usual ones.
- **Pin what you add**: a new package goes into `requirements.txt` with `==` in the same PR.
- **Every experiment is reproducible**: a config in `configs/`, a seed, and metrics exported to
  `runs/` (see [runs/README.md](runs/README.md)). Log to the tracker and to disk, not only to the
  terminal.
- **The test set is frozen** at the *Evaluation sets* milestone and run once, for the final
  numbers. Tune on dev only.
- **`src/orgmemory/schemas.py`** changes need a review from every module owner.
- **GPU time**: one shared queue of runs; checkpoint often so a run can resume.
