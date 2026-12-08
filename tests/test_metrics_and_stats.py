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


# ----------------------------------------------------------------- hand-computed cases (#13)

WIN_NOW = TimeWindow(utc(2002, 6, 25), utc(2002, 6, 25))
# Three versions of one decision: v1 (Jan) -> v2 (Mar) -> v3 (May).
VERSIONS = (
    Version("v1", utc(2001, 1, 10)),
    Version("v2", utc(2001, 3, 10)),
    Version("v3", utc(2001, 5, 10)),
)


def answer_picking(doc_id: str | None, *, changed: bool = False, as_of: str | None = None) -> Answer:
    """An answer whose resolver picked `doc_id` as current (and `as_of` as the as-of version)."""
    if doc_id is None:
        return Answer(found=False, sentences=[], resolution=None)

    def cand(d):
        return None if d is None else Candidate(d, f"{d}:0", utc(2001, 1, 1), "g")

    return Answer(
        found=True,
        sentences=[("s", (doc_id,))],
        resolution=Resolution(as_of=cand(as_of), current=cand(doc_id), changed=changed),
    )


def changed_item(qid: str, intent: str = "current", window: TimeWindow = WIN_NOW) -> EvalItem:
    return EvalItem(qid, "val", "changed", "What is the decision?", window, intent, VERSIONS)


def standard_item(qid: str) -> EvalItem:
    only = (Version("s1", utc(2001, 1, 1)),)
    return EvalItem(qid, "val", "standard", "What was decided?", WIN_NOW, "current", only)


def test_current_question_picking_an_older_version_is_stale():
    item = changed_item("C")  # gold = v3, stale = {v1, v2}
    stale = score_item(item, answer_picking("v1"), ranked_doc_ids=["v1", "v3"])
    assert (stale.ta_at_1, stale.stale_at_1, stale.future_at_1) == (0.0, 100.0, None)
    right = score_item(item, answer_picking("v3"), ranked_doc_ids=["v3"])
    assert (right.ta_at_1, right.stale_at_1) == (100.0, 0.0)
    unrelated = score_item(item, answer_picking("x"), ranked_doc_ids=["x"])
    assert (unrelated.ta_at_1, unrelated.stale_at_1) == (0.0, 0.0), "a wrong document is not stale"


def test_as_of_question_separates_stale_gold_and_future():
    # Asked as of April: v2 (March) was in force, v1 is stale, v3 (May) did not exist yet.
    item = changed_item("A", "as_of", TimeWindow(utc(2001, 4, 1), utc(2001, 4, 15)))
    assert (item.gold(), item.stale_ids(), item.future_ids()) == ("v2", {"v1"}, {"v3"})
    rows = {
        pick: score_item(item, answer_picking(pick, as_of=pick), ranked_doc_ids=[pick])
        for pick in ("v1", "v2", "v3")
    }
    assert [(o.ta_at_1, o.stale_at_1, o.future_at_1) for o in rows.values()] == [
        (0.0, 100.0, 0.0),
        (100.0, 0.0, 0.0),
        (0.0, 0.0, 100.0),
    ]


def test_retrieval_metrics_count_any_version_as_relevant():
    out = score_item(changed_item("R"), answer_picking("v3"), ranked_doc_ids=["a", "b", "v1", "c", "d", "e"])
    assert (out.recall_at_1, out.recall_at_5, out.recall_at_10) == (0.0, 100.0, 100.0)
    assert out.mrr_at_10 == pytest.approx(100.0 / 3)
    ranked = [f"x{i}" for i in range(12)] + ["v1"]
    miss = score_item(changed_item("M"), answer_picking("v3"), ranked_doc_ids=ranked)
    assert (miss.recall_at_10, miss.mrr_at_10) == (0.0, 0.0), "rank 13 is outside @10"


def test_aggregate_matches_hand_computed_values():
    outcomes = [
        # changed, current intent: 2 stale picks, 1 right with flag, 1 refusal
        score_item(changed_item("c1"), answer_picking("v1"), ranked_doc_ids=["v1"]),
        score_item(changed_item("c2"), answer_picking("v2", changed=True), ranked_doc_ids=["v2"]),
        score_item(changed_item("c3"), answer_picking("v3", changed=True), ranked_doc_ids=["v3"]),
        score_item(changed_item("c4"), answer_picking(None), ranked_doc_ids=[]),
        # standard: one correct without flag, one wrongly flagged as changed
        score_item(standard_item("s1"), answer_picking("s1"), ranked_doc_ids=["s1"]),
        score_item(standard_item("s2"), answer_picking("s1", changed=True), ranked_doc_ids=["s1"]),
        # unanswerable: one refused, one answered
        score_item(EvalItem("u1", "val", "unanswerable", "Q?", WIN_NOW, "current", ()), answer_picking(None)),
        score_item(EvalItem("u2", "val", "unanswerable", "Q?", WIN_NOW, "current", ()), answer_picking("z")),
    ]
    agg = aggregate_outcomes(outcomes)

    assert agg["ta_at_1"] == pytest.approx(25.0)  # 1 of 4 changed
    assert agg["stale_at_1"] == pytest.approx(50.0)  # c1, c2 of 4; the refusal c4 counts as not stale
    assert agg["changed_answer_rate"] == pytest.approx(75.0)  # 3 of 4 answered
    assert agg["stale_at_1_answered"] == pytest.approx(200.0 / 3)  # 2 of the 3 answered

    # Flag over changed + standard: TP = c2, c3; FP = s2; FN = c1, c4.
    assert agg["change_flag_precision"] == pytest.approx(200.0 / 3)
    assert agg["change_flag_recall"] == pytest.approx(50.0)
    assert agg["change_flag_f1"] == pytest.approx(2 * (200 / 3) * 50 / (200 / 3 + 50))

    assert agg["refusal_rate"] == pytest.approx(50.0)  # u1 of u1, u2
    assert agg["false_refusal_rate"] == pytest.approx(100.0 / 6)  # c4 of 6 answerable
    assert agg["refusal_accuracy"] == pytest.approx(600.0 / 8)  # all but c4 and u2


def test_mcnemar_exact_p_value_matches_the_binomial_formula():
    from math import comb

    # 7 questions only system A gets right, 2 only B: p = 2 * P(X <= 2), X ~ Bin(9, 0.5)
    a = [True] * 7 + [False] * 2 + [True] * 5
    b = [False] * 7 + [True] * 2 + [True] * 5
    out = mcnemar_test(a, b)
    expected = 2 * sum(comb(9, i) for i in range(3)) / 2**9
    assert (out["a_only"], out["b_only"], out["discordant"]) == (7, 2, 9)
    assert out["p_value"] == pytest.approx(expected)


def test_paired_bootstrap_constant_difference_has_a_zero_width_ci():
    diff, lo, hi = paired_bootstrap([100.0, 0.0, 100.0, 0.0], [50.0, -50.0, 50.0, -50.0], n_resamples=500)
    assert diff == lo == hi == pytest.approx(50.0)
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])
