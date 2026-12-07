"""Unit tests for canonical evaluation metrics and paired statistical tests (#13)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orgmemory.eval.metrics import QuestionOutcome, aggregate_outcomes, score_item
from orgmemory.eval.stats import mcnemar_test, paired_bootstrap
from orgmemory.schemas import Answer, Candidate, EvalItem, Resolution, TimeWindow, Version


def utc(y: int, m: int, d: int, h: int = 10) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def test_score_item_near_dup_cluster_and_aggregate_outcomes():
    win = TimeWindow(utc(2002, 6, 25), utc(2002, 6, 25))
    std = EvalItem("S1", "val", "standard", "Q std?", win, "current", (Version("d_gold", utc(2001, 1, 1)),))
    chg = EvalItem(
        "C1",
        "val",
        "changed",
        "Q chg?",
        TimeWindow(utc(2001, 2, 1), utc(2001, 2, 15)),
        "as_of",
        (Version("d_v1", utc(2001, 1, 10)), Version("d_v2", utc(2001, 3, 1))),
    )
    una = EvalItem("U1", "val", "unanswerable", "Q una?", win, "current", ())

    # Near duplicate of d_gold hits under cluster_map
    ans_std = Answer(
        found=True,
        sentences=[("ok", ("d_dup",))],
        resolution=Resolution(
            as_of=None,
            current=Candidate("d_dup", "d_dup:0", utc(2001, 1, 1), "g1"),
            changed=False,
        ),
        timings_ms={"retrieve": 5.0, "rerank": 5.0},
    )
    out_std = score_item(
        std,
        ans_std,
        ranked_doc_ids=["d_other", "d_dup"],
        cluster_map={"d_gold": "cl_1", "d_dup": "cl_1"},
    )
    assert out_std.recall_at_1 == 0.0
    assert out_std.recall_at_5 == 100.0
    assert out_std.mrr_at_10 == pytest.approx(50.0)

    # Stale/future check on as_of changed item
    out_chg = score_item(
        chg,
        Answer(
            found=True,
            sentences=[("old", ("d_v2",))],
            resolution=Resolution(
                as_of=Candidate("d_v2", "d_v2:0", utc(2001, 3, 1), "g2"),
                current=Candidate("d_v2", "d_v2:0", utc(2001, 3, 1), "g2"),
                changed=False,
            ),
            timings_ms={"retrieve": 20.0},
        ),
        ranked_doc_ids=["d_v2", "d_v1"],
    )
    assert out_chg.ta_at_1 == 0.0
    assert out_chg.future_at_1 == 100.0

    out_una = score_item(
        una,
        Answer(found=False, sentences=[], resolution=None, timings_ms={"retrieve": 2.0}),
    )
    assert isinstance(out_una, QuestionOutcome)

    agg = aggregate_outcomes([out_std, out_chg, out_una], leak_rate=0.0)
    assert agg["recall_at_5"] == 100.0
    assert agg["future_at_1"] == 100.0
    assert agg["refusal_rate"] == 100.0
    assert agg["refusal_accuracy"] == 100.0
    assert agg["p95_retrieval_ms"] == pytest.approx(19.0)


def test_paired_bootstrap_and_mcnemar_validation_and_math():
    diff, lo, hi = paired_bootstrap([100.0, 50.0, 100.0], [0.0, 50.0, 0.0], n_resamples=300, seed=7)
    assert diff == pytest.approx(200.0 / 3.0)
    assert lo <= diff <= hi

    with pytest.raises(ValueError):
        paired_bootstrap([], [])
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])

    tie = mcnemar_test([True, False], [True, False])
    assert tie["discordant"] == 0 and tie["p_value"] == 1.0

    sig = mcnemar_test([True] * 12, [False] * 12)
    assert sig["a_only"] == 12 and sig["b_only"] == 0 and sig["p_value"] < 0.001

    with pytest.raises(ValueError):
        mcnemar_test([], [])
