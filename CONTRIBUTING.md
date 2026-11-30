# Working rules

The instructor checks the contribution report against Git history, so these rules protect everyone.

1. **Commit as yourself.** Before the first commit:
   `git config --global user.name "Surname Given"` and
   `git config --global user.email <the e-mail on your GitHub account>`.
   Commits with another e-mail do not show up as yours.
2. **Branch, then pull request.** Branch name `<name>/<topic>`, e.g. `aysel/enron-stats`.
   No direct pushes to `main`. Every PR is reviewed by someone from a different module.
3. **Small and often.** Push at least every couple of days. Code dumped on the last day does not count.
4. **Never commit** data, checkpoints, `kaggle.json`, `.env` or tokens. `.gitignore` covers the usual ones.
5. **Pin what you add.** A new package goes into `requirements.txt` with `==` in the same PR.
6. **Every experiment is reproducible:** a config file in `configs/`, a seed, and exported metrics in
   `runs/` (see `runs/README.md`). Log to the tracker and to disk, not only to the terminal.
7. **The test set is frozen on 5 Dec.** Tune on validation only. The final evaluation touches it once.
8. **GPU time:** keep a shared queue of runs; checkpoint often so a run can resume.
