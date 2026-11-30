# Tracked runs

One folder per run, committed: `runs/<YYYY-MM-DD>_<model>_<config>_s<seed>/`

- `config.yaml` — the exact config used
- `metrics.json` — final validation (and, once, test) metrics
- `history.csv` — per-step / per-epoch metrics
- `meta.json` — git commit hash, hardware (e.g. Kaggle T4 / A100 MIG), wall time, package versions

Checkpoints stay out of git (`runs/**/checkpoints/` is ignored). If you use W&B or MLflow, also export
the run here, so the graders can read it without an account.
