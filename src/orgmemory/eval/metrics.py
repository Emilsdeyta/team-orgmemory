"""Per-question and aggregate evaluation metrics (ARCHITECTURE §7.2, issue #13).

Provides the single canonical implementation of retrieval (``Recall@k``, ``MRR@10``),
temporal accuracy (``TA@1``, ``Stale@1``, ``Future@1``), change-flag F1, refusal
accuracy, leak rate, and p95 latency used across evaluation and ablation scripts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from orgmemory.schemas import Answer, Candidate, EvalItem


def load_near_dup_map(path: str | Path | None) -> dict[str, str]:
    """Optional ``doc_id -> cluster_id`` map so near copies count as hits (DATA.md)."""
    if path is None or not Path(path).exists():
        return {}
    df = pd.read_parquet(path, columns=["doc_id", "cluster_id"])
    return dict(zip(df["doc_id"].astype(str), df["cluster_id"].astype(str), strict=True))


def _canonical(doc_id: str, cluster_map: Mapping[str, str]) -> str:
    return cluster_map.get(doc_id, doc_id)


def _dedup_doc_ids(candidates: Sequence[Candidate]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        if c.doc_id and c.doc_id not in seen:
            seen.add(c.doc_id)
            ordered.append(c.doc_id)
    return ordered


def _rank_list(answer: Answer) -> list[str]:
    """Fallback ranked doc_ids when no pre-resolver reranker list is available."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(did: str | None) -> None:
        if did and did not in seen:
            seen.add(did)
            ordered.append(did)

    if answer.resolution is not None:
        _add(answer.resolution.current.doc_id if answer.resolution.current else None)
        _add(answer.resolution.as_of.doc_id if answer.resolution.as_of else None)
        for c in answer.resolution.timeline:
            _add(c.doc_id)
    for _, cids in answer.sentences:
        for d in cids:
            _add(d)
    return ordered


def _pick_doc(item: EvalItem, answer: Answer) -> str | None:
    if not answer.found or answer.resolution is None:
        return None
    cand: Candidate | None = (
        answer.resolution.as_of if item.intent == "as_of" else answer.resolution.current
    )
    if cand is not None:
        return cand.doc_id
    ranked = _rank_list(answer)
    return ranked[0] if ranked else None


@dataclass
class QuestionOutcome:
    qid: str
    qtype: str
    intent: str
    recall_at_1: float | None
    recall_at_5: float | None
    recall_at_10: float | None
    mrr_at_10: float | None
    ta_at_1: float | None
    stale_at_1: float | None
    future_at_1: float | None
    pred_changed: bool
    gold_changed: bool
    found: bool
    retrieval_ms: float


def score_item(
    item: EvalItem,
    answer: Answer,
    *,
    ranked_doc_ids: Sequence[str] | None = None,
    cluster_map: Mapping[str, str] | None = None,
) -> QuestionOutcome:
    """Compute per-question metrics anchored on ``EvalItem.gold()``, ``stale_ids()``, ``future_ids()``."""
    cmap = cluster_map or {}
    ranked = list(ranked_doc_ids) if ranked_doc_ids is not None else _rank_list(answer)
    ranked_canon = [_canonical(d, cmap) for d in ranked]

    rel_canon = {_canonical(d, cmap) for d in item.relevant_ids()}
    is_answerable = item.qtype != "unanswerable"

    r1 = r5 = r10 = mrr10 = None
    if is_answerable and rel_canon:
        r1 = 100.0 if any(c in rel_canon for c in ranked_canon[:1]) else 0.0
        r5 = 100.0 if any(c in rel_canon for c in ranked_canon[:5]) else 0.0
        r10 = 100.0 if any(c in rel_canon for c in ranked_canon[:10]) else 0.0
        mrr_val = 0.0
        for idx, c in enumerate(ranked_canon[:10], 1):
            if c in rel_canon:
                mrr_val = 100.0 / idx
                break
        mrr10 = mrr_val

    pick = _pick_doc(item, answer)
    pick_canon = _canonical(pick, cmap) if pick is not None else None
    ta1 = stale1 = future1 = None
    if item.qtype == "changed":
        gold = item.gold()
        gold_canon = _canonical(gold, cmap) if gold is not None else None
        stale_canon = {_canonical(d, cmap) for d in item.stale_ids()}
        future_canon = {_canonical(d, cmap) for d in item.future_ids()}
        ta1 = 100.0 if (pick_canon is not None and pick_canon == gold_canon) else 0.0
        stale1 = 100.0 if (pick_canon is not None and pick_canon in stale_canon) else 0.0
        if item.intent == "as_of":
            future1 = 100.0 if (pick_canon is not None and pick_canon in future_canon) else 0.0

    pred_changed = bool(answer.resolution and answer.resolution.changed)
    ret_ms = sum(answer.timings_ms.get(s, 0.0) for s in ("plan", "retrieve", "expand", "rerank"))

    return QuestionOutcome(
        qid=item.qid,
        qtype=item.qtype,
        intent=item.intent,
        recall_at_1=r1,
        recall_at_5=r5,
        recall_at_10=r10,
        mrr_at_10=mrr10,
        ta_at_1=ta1,
        stale_at_1=stale1,
        future_at_1=future1,
        pred_changed=pred_changed,
        gold_changed=(item.qtype == "changed"),
        found=answer.found,
        retrieval_ms=ret_ms,
    )


def aggregate_outcomes(
    outcomes: Sequence[QuestionOutcome],
    *,
    leak_rate: float = 0.0,
) -> dict[str, float]:
    """Aggregate per-question outcomes into ARCHITECTURE §7.2 summary metrics."""

    def _mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else float("nan")

    ans = [o for o in outcomes if o.qtype != "unanswerable"]
    std = [o for o in outcomes if o.qtype == "standard"]
    chg = [o for o in outcomes if o.qtype == "changed"]
    una = [o for o in outcomes if o.qtype == "unanswerable"]
    chg_as_of = [o for o in chg if o.intent == "as_of"]

    # Change flag over changed + standard questions (ARCHITECTURE §7.2); unanswerable ones are scored
    # by the abstention metrics instead.
    tp = sum(o.pred_changed and o.gold_changed for o in ans)
    fp = sum(o.pred_changed and not o.gold_changed for o in ans)
    fn = sum((not o.pred_changed) and o.gold_changed for o in ans)
    cf_prec = (100.0 * tp / (tp + fp)) if (tp + fp) else 0.0
    cf_rec = (100.0 * tp / (tp + fn)) if (tp + fn) else 0.0
    cf_f1 = (2 * cf_prec * cf_rec / (cf_prec + cf_rec)) if (cf_prec + cf_rec) else 0.0

    refusal_rate = 100.0 * sum(not o.found for o in una) / len(una) if una else float("nan")
    false_refusal = 100.0 * sum(not o.found for o in ans) / len(ans) if ans else float("nan")
    correct_abstain = sum(o.found == (o.qtype != "unanswerable") for o in outcomes)
    refusal_acc = 100.0 * correct_abstain / len(outcomes) if outcomes else float("nan")

    # Stale@1 counts a refusal as "not stale", so a system that refuses more looks better on it.
    # Report the answer rate on changed questions and Stale@1 among the answered ones next to it.
    chg_answered = [o for o in chg if o.found]
    changed_answer_rate = 100.0 * len(chg_answered) / len(chg) if chg else float("nan")

    latencies = [o.retrieval_ms for o in outcomes]
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0

    return {
        "recall_at_1": _mean([o.recall_at_1 for o in ans if o.recall_at_1 is not None]),
        "recall_at_5": _mean([o.recall_at_5 for o in ans if o.recall_at_5 is not None]),
        "recall_at_10": _mean([o.recall_at_10 for o in ans if o.recall_at_10 is not None]),
        "recall_at_5_standard": _mean([o.recall_at_5 for o in std if o.recall_at_5 is not None]),
        "mrr_at_10": _mean([o.mrr_at_10 for o in ans if o.mrr_at_10 is not None]),
        "ta_at_1": _mean([o.ta_at_1 for o in chg if o.ta_at_1 is not None]),
        "stale_at_1": _mean([o.stale_at_1 for o in chg if o.stale_at_1 is not None]),
        "future_at_1": _mean([o.future_at_1 for o in chg_as_of if o.future_at_1 is not None]),
        "changed_answer_rate": changed_answer_rate,
        "stale_at_1_answered": _mean([o.stale_at_1 for o in chg_answered if o.stale_at_1 is not None]),
        "change_flag_precision": cf_prec,
        "change_flag_recall": cf_rec,
        "change_flag_f1": cf_f1,
        "refusal_rate": refusal_rate,
        "false_refusal_rate": false_refusal,
        "refusal_accuracy": refusal_acc,
        "leak_rate": leak_rate,
        "p95_retrieval_ms": p95_ms,
    }
