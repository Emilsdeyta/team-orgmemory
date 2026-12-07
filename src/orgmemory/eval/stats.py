"""Paired statistical tests for evaluation comparisons (ARCHITECTURE §7.3, issue #13)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest


def paired_bootstrap(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for ``mean(a) - mean(b)`` over identical questions."""
    a = np.asarray(a_scores, dtype=float)
    b = np.asarray(b_scores, dtype=float)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("a_scores and b_scores must be non-empty arrays of identical length")
    diffs = a - b
    observed = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return observed, float(lo), float(hi)


def mcnemar_test(a_hits: Sequence[bool | float], b_hits: Sequence[bool | float]) -> dict[str, Any]:
    """Exact two-sided McNemar's test over discordant binary outcomes."""
    a = [bool(x) for x in a_hits]
    b = [bool(x) for x in b_hits]
    if len(a) != len(b) or not a:
        raise ValueError("a_hits and b_hits must be non-empty sequences of equal length")
    a_only = sum(x and not y for x, y in zip(a, b, strict=True))
    b_only = sum(y and not x for x, y in zip(a, b, strict=True))
    n_disc = a_only + b_only
    p_value = 1.0 if n_disc == 0 else float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "discordant": n_disc, "p_value": p_value}
