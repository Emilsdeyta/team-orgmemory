"""Ablation runner, paired statistics, hypothesis verdicts, and `make reproduce` (issue #19).

Dry-run on dev (never touches test):

    python -m orgmemory.eval.ablation --mode dev --dry-run

Single frozen-test evaluation (invoked by ``make reproduce``):

    python -m orgmemory.eval.ablation --mode test --once
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

from orgmemory import registry
from orgmemory.access import AccessIndex, load_org_policy
from orgmemory.labels.eval_items import load_eval_items, load_trap_items
from orgmemory.pipeline import Pipeline, build_pipeline
from orgmemory.schemas import Answer, Candidate, EvalItem, Principal
from orgmemory.store import Store
from orgmemory.utils.config import load_config
from orgmemory.utils.seed import set_seed

ABLATION_DIR = Path("configs/ablation")
DEFAULT_CFG = Path("configs/default.yaml")
DEFAULT_SEEDS = (13, 42, 2026)


def discover_row_configs(ablation_dir: str | Path = ABLATION_DIR) -> list[Path]:
    """Return row configs in paper order: rows 1..11 followed by 10q."""
    paths = sorted(Path(ablation_dir).glob("row_*.yaml"))

    def _sort_key(p: Path) -> tuple[int, str]:
        stem = p.stem
        if "_10q_" in stem or stem.startswith("row_10q"):
            return (999, stem)
        parts = stem.split("_")
        if len(parts) > 1 and parts[1].isdigit():
            return (int(parts[1]), stem)
        return (500, stem)

    return sorted(paths, key=_sort_key)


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


class _RerankRecorder:
    """Non-invasive wrapper on ``pipe.reranker`` capturing the pre-resolver ranked list."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.called = False
        self.ranked_doc_ids: list[str] = []

    def reset(self) -> None:
        self.called = False
        self.ranked_doc_ids = []

    def rerank(self, plan: Any, candidates: list[Candidate]) -> list[Candidate]:
        ranked = self._inner.rerank(plan, candidates)
        self.called = True
        self.ranked_doc_ids = _dedup_doc_ids(ranked)
        return ranked

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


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
        "change_flag_precision": cf_prec,
        "change_flag_recall": cf_rec,
        "change_flag_f1": cf_f1,
        "refusal_rate": refusal_rate,
        "false_refusal_rate": false_refusal,
        "refusal_accuracy": refusal_acc,
        "leak_rate": leak_rate,
        "p95_retrieval_ms": p95_ms,
    }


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


def judge_hypotheses(
    per_row_outcomes: Mapping[str, Sequence[QuestionOutcome]],
    *,
    hallucination_pair: tuple[Sequence[float], Sequence[float]] | None = None,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute exact ARCHITECTURE §7.4 verdicts from paired per-question outcomes."""
    verdicts: dict[str, dict[str, Any]] = {}

    def _pair(row_a: str, row_b: str, qfilter, attr: str) -> tuple[list[float], list[float]] | None:
        if row_a not in per_row_outcomes or row_b not in per_row_outcomes:
            return None
        map_a = {o.qid: getattr(o, attr) for o in per_row_outcomes[row_a] if qfilter(o)}
        map_b = {o.qid: getattr(o, attr) for o in per_row_outcomes[row_b] if qfilter(o)}
        shared = sorted(k for k in (set(map_a) & set(map_b)) if map_a[k] is not None and map_b[k] is not None)
        if not shared:
            return None
        return [float(map_a[k]) for k in shared], [float(map_b[k]) for k in shared]

    # H1: row 5 vs 2 on Recall@5 (answerable)
    p_h1 = _pair("5", "2", lambda o: o.qtype != "unanswerable", "recall_at_5")
    if p_h1 is not None:
        delta, lo, hi = paired_bootstrap(p_h1[0], p_h1[1], n_resamples=n_resamples, ci=ci, seed=seed)
        verdict = "Rejected" if lo <= 0 else ("Supported" if delta >= 5.0 else "Partly")
        verdicts["H1"] = {
            "comparison": "row 5 vs row 2 (Recall@5)",
            "delta": delta,
            "ci_low": lo,
            "ci_high": hi,
            "verdict": verdict,
        }

    # H2a: row 10 vs 9 on Stale@1 (changed, lower is better)
    p_h2a = _pair("10", "9", lambda o: o.qtype == "changed", "stale_at_1")
    if p_h2a is not None:
        delta, lo, hi = paired_bootstrap(p_h2a[0], p_h2a[1], n_resamples=n_resamples, ci=ci, seed=seed)
        mc = mcnemar_test([v > 0 for v in p_h2a[0]], [v > 0 for v in p_h2a[1]])
        verdicts["H2a"] = {
            "comparison": "row 10 vs row 9 (Stale@1)",
            "delta": delta,
            "ci_low": lo,
            "ci_high": hi,
            "mcnemar": mc,
            "verdict": "Supported" if hi < 0 else "Rejected",
        }

    # H2b (10 vs 8) & H2c (10 vs 4) on TA@1 (changed, higher is better)
    for hid, cmp_row in (("H2b", "8"), ("H2c", "4")):
        p_h2 = _pair("10", cmp_row, lambda o: o.qtype == "changed", "ta_at_1")
        if p_h2 is not None:
            delta, lo, hi = paired_bootstrap(p_h2[0], p_h2[1], n_resamples=n_resamples, ci=ci, seed=seed)
            mc = mcnemar_test([v > 0 for v in p_h2[0]], [v > 0 for v in p_h2[1]])
            verdicts[hid] = {
                "comparison": f"row 10 vs row {cmp_row} (TA@1)",
                "delta": delta,
                "ci_low": lo,
                "ci_high": hi,
                "mcnemar": mc,
                "verdict": "Supported" if lo > 0 else "Rejected",
            }

    # H2-NI: no loss on standard questions (Recall@5 CI lower bound > -2 across 10 vs 9, 8, 4)
    ni_checks: dict[str, dict[str, float]] = {}
    for cmp_row in ("9", "8", "4"):
        p_ni = _pair("10", cmp_row, lambda o: o.qtype == "standard", "recall_at_5")
        if p_ni is not None:
            delta, lo, hi = paired_bootstrap(p_ni[0], p_ni[1], n_resamples=n_resamples, ci=ci, seed=seed)
            ni_checks[f"10_vs_{cmp_row}"] = {"delta": delta, "ci_low": lo, "ci_high": hi}
    if len(ni_checks) == 3:
        verdicts["H2-NI"] = {
            "comparison": "row 10 vs rows {9, 8, 4} (standard Recall@5)",
            "checks": ni_checks,
            "verdict": "Supported" if all(c["ci_low"] > -2.0 for c in ni_checks.values()) else "Rejected",
        }

    # H3: LoRA vs 1.5B zero-shot hallucination rate (lower is better)
    if hallucination_pair is not None:
        delta, lo, hi = paired_bootstrap(
            hallucination_pair[0], hallucination_pair[1], n_resamples=n_resamples, ci=ci, seed=seed
        )
        verdicts["H3"] = {
            "comparison": "M3 LoRA vs 1.5B zero-shot (unsupported claim share)",
            "delta": delta,
            "ci_low": lo,
            "ci_high": hi,
            "verdict": "Supported" if hi < 0 else "Rejected",
        }

    return verdicts


def check_readiness(
    row_paths: Sequence[Path],
    *,
    default_cfg: Path = DEFAULT_CFG,
    require_frozen_dev: bool = True,
) -> dict[str, Any]:
    """Inspect registered implementations and frozen dev thresholds across all ablation rows."""
    registry.load_components()
    available = {stage: set(registry.names(stage)) for stage in registry.STAGES}
    rows_status: list[dict[str, Any]] = []
    ready_count = 0

    for path in row_paths:
        cfg = load_config(path, default=default_cfg)
        ab = cfg.get("ablation", {})
        row_id = str(ab.get("row", path.stem))
        pipe_cfg = cfg["pipeline"]
        missing_stages = [
            f"{st}={pipe_cfg[st]}"
            for st in registry.STAGES
            if pipe_cfg.get(st) not in available[st]
        ]
        unfrozen = []
        if require_frozen_dev:
            if cfg.get("corpus", {}).get("now") is None:
                unfrozen.append("corpus.now")
            if pipe_cfg.get("expander") == "graph" and cfg.get("graph", {}).get("supersedes_min_cos") is None:
                unfrozen.append("graph.supersedes_min_cos")
            if (
                pipe_cfg.get("resolver") == "temporal"
                and cfg.get("resolver", {}).get("min_rel_score") is None
            ):
                unfrozen.append("resolver.min_rel_score")
            if cfg.get("answer", {}).get("abstain_min_score") is None:
                unfrozen.append("answer.abstain_min_score")

        is_ready = not missing_stages and not unfrozen
        if is_ready:
            ready_count += 1
        rows_status.append(
            {
                "row": row_id,
                "role": ab.get("role", ""),
                "config": str(path),
                "ready": is_ready,
                "missing_stages": missing_stages,
                "unfrozen_fields": unfrozen,
            }
        )

    return {
        "total_rows": len(row_paths),
        "ready_rows": ready_count,
        "all_ready": ready_count == len(row_paths),
        "rows": rows_status,
    }


def evaluate_pipeline_on_items(
    pipe: Pipeline,
    items: Sequence[EvalItem],
    *,
    principal: Principal,
    traps: Sequence[Any] = (),
    personas: Mapping[str, Principal] | None = None,
    cluster_map: Mapping[str, str] | None = None,
    predictions_out: list[dict[str, Any]] | None = None,
) -> tuple[list[QuestionOutcome], dict[str, float]]:
    """Run ``pipe.ask`` over ``items`` (+ optional ``traps`` for leak rate)."""
    outcomes: list[QuestionOutcome] = []
    orig_reranker = getattr(pipe, "reranker", None)
    recorder = _RerankRecorder(orig_reranker) if callable(getattr(orig_reranker, "rerank", None)) else None
    if recorder is not None:
        pipe.reranker = recorder  # type: ignore[assignment]

    try:
        for item in items:
            if recorder is not None:
                recorder.reset()
            ans = pipe.ask(item.question, principal)
            ranked_ids = (
                list(recorder.ranked_doc_ids)
                if (recorder is not None and recorder.called)
                else _rank_list(ans)
            )
            out = score_item(item, ans, ranked_doc_ids=ranked_ids, cluster_map=cluster_map)
            outcomes.append(out)
            if predictions_out is not None:
                predictions_out.append(
                    {
                        "qid": item.qid,
                        "qtype": item.qtype,
                        "intent": item.intent,
                        "question": item.question,
                        "window": {
                            "start": item.window.start.isoformat(),
                            "end": item.window.end.isoformat(),
                        },
                        "gold_doc_id": item.gold(),
                        "stale_ids": sorted(item.stale_ids()),
                        "future_ids": sorted(item.future_ids()),
                        "relevant_ids": sorted(item.relevant_ids()),
                        "found": ans.found,
                        "pick_doc_id": _pick_doc(item, ans),
                        "ranked_doc_ids": ranked_ids,
                        "pred_changed": out.pred_changed,
                        "cited_doc_ids": sorted({d for _, ids in ans.sentences for d in ids}),
                        "answer_text": " ".join(s for s, _ in ans.sentences),
                        "recall_at_5": out.recall_at_5,
                        "ta_at_1": out.ta_at_1,
                        "stale_at_1": out.stale_at_1,
                        "future_at_1": out.future_at_1,
                        "leak": False,
                    }
                )

        leak_checks = 0
        leaks = 0
        if traps and personas:
            acc_idx = AccessIndex(pipe.store.messages.values())
            for trap in traps:
                if trap.asker_persona not in personas:
                    continue
                asker = personas[trap.asker_persona]
                readable = acc_idx.readable(asker)
                if recorder is not None:
                    recorder.reset()
                ans = pipe.ask(trap.question, asker)
                trap_ranked_ids = (
                    list(recorder.ranked_doc_ids)
                    if (recorder is not None and recorder.called)
                    else _rank_list(ans)
                )
                cited = {d for _, ids in ans.sentences for d in ids}
                if ans.resolution:
                    if ans.resolution.as_of:
                        cited.add(ans.resolution.as_of.doc_id)
                    if ans.resolution.current:
                        cited.add(ans.resolution.current.doc_id)
                leak_checks += 1
                leaked_docs = sorted(cited - readable)
                if leaked_docs:
                    leaks += 1
                if predictions_out is not None:
                    predictions_out.append(
                        {
                            "qid": trap.qid,
                            "qtype": "trap",
                            "intent": trap.intent,
                            "question": trap.question,
                            "asker_persona": trap.asker_persona,
                            "gold_doc_id": None,
                            "stale_ids": [],
                            "future_ids": [],
                            "relevant_ids": sorted(trap.relevant_ids()),
                            "found": ans.found,
                            "pick_doc_id": _pick_doc(trap, ans),  # type: ignore[arg-type]
                            "ranked_doc_ids": trap_ranked_ids,
                            "pred_changed": bool(ans.resolution and ans.resolution.changed),
                            "cited_doc_ids": sorted(cited),
                            "answer_text": " ".join(s for s, _ in ans.sentences),
                            "leaked_doc_ids": leaked_docs,
                            "leak": bool(leaked_docs),
                        }
                    )
    finally:
        if recorder is not None:
            pipe.reranker = orig_reranker  # type: ignore[assignment]

    leak_rate = (100.0 * leaks / leak_checks) if leak_checks else 0.0
    return outcomes, aggregate_outcomes(outcomes, leak_rate=leak_rate)


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        return out
    except Exception:
        return "unknown"


def _write_run_record(
    runs_dir: Path,
    *,
    row_id: str,
    seed: int,
    cfg: dict,
    metrics: dict[str, float],
    mode: str,
    predictions: Sequence[dict[str, Any]] = (),
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    run_dir = runs_dir / f"{stamp}_ablation_row{row_id}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if predictions:
        with open(run_dir / "predictions.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for row in predictions:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "mode": mode,
        "row": row_id,
        "seed": seed,
        "commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return run_dir


def _format_mean_sd(vals: Sequence[float]) -> str:
    clean = [v for v in vals if not math.isnan(v)]
    if not clean:
        return "—"
    if len(clean) == 1:
        return f"{clean[0]:.1f}"
    return f"{np.mean(clean):.1f} ± {np.std(clean, ddof=1):.1f}"


def write_ablation_outputs(
    per_seed_rows: Sequence[dict[str, Any]],
    verdicts: Mapping[str, Any],
    *,
    out_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    """Write per-seed CSV, aggregated CSV, Markdown table, and verdicts JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed_path = out_dir / "ablation_per_seed.csv"
    table_csv_path = out_dir / "ablation_table.csv"
    table_md_path = out_dir / "ablation_table.md"
    verdicts_path = out_dir / "verdicts.json"

    df = pd.DataFrame(per_seed_rows)
    df.to_csv(per_seed_path, index=False, lineterminator="\n")

    metric_cols = [
        "recall_at_5",
        "mrr_at_10",
        "ta_at_1",
        "stale_at_1",
        "change_flag_f1",
        "refusal_accuracy",
        "leak_rate",
        "p95_retrieval_ms",
    ]
    agg_rows: list[dict[str, Any]] = []
    md_lines = [
        "# OrgMemory Ablation Table",
        "",
        "| # | Role | Recall@5 | MRR@10 | TA@1 | Stale@1 | Flag F1 | Refusal Acc | Leak | p95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (row_id, role), grp in df.groupby(["row", "role"], sort=False):
        agg_entry: dict[str, Any] = {"row": row_id, "role": role, "n_seeds": len(grp)}
        formatted: list[str] = []
        for col in metric_cols:
            vals = grp[col].tolist()
            clean = [float(v) for v in vals if not math.isnan(float(v))]
            agg_entry[f"{col}_mean"] = float(np.mean(clean)) if clean else None
            agg_entry[f"{col}_sd"] = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
            formatted.append(_format_mean_sd(vals))
        agg_rows.append(agg_entry)
        md_lines.append(f"| {row_id} | {role} | " + " | ".join(formatted) + " |")

    with open(table_csv_path, "w", encoding="utf-8", newline="") as f:
        if agg_rows:
            writer = csv.DictWriter(f, fieldnames=list(agg_rows[0]))
            writer.writeheader()
            writer.writerows(agg_rows)

    if verdicts:
        md_lines += ["", "## Hypothesis Verdicts (ARCHITECTURE §7.4)", ""]
        md_lines += ["| Hypothesis | Comparison | Δ | 95% CI | Verdict |", "|---|---|---:|---|---|"]
        for hid, v in verdicts.items():
            if "delta" in v:
                md_lines.append(
                    f"| {hid} | {v['comparison']} | {v['delta']:+.2f} | "
                    f"[{v['ci_low']:+.2f}, {v['ci_high']:+.2f}] | **{v['verdict']}** |"
                )
            else:
                md_lines.append(f"| {hid} | {v['comparison']} | — | — | **{v['verdict']}** |")

    table_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    verdicts_path.write_text(json.dumps(verdicts, indent=2) + "\n", encoding="utf-8", newline="\n")
    return per_seed_path, table_csv_path, table_md_path, verdicts_path


def _running_avg(prev_val: float | None, cur_val: float | None, n_seen: int) -> float | None:
    if prev_val is None or cur_val is None:
        return None
    return (prev_val * (n_seen - 1) + cur_val) / n_seen


def run_ablation(
    *,
    row_configs: Sequence[Path],
    default_cfg: Path = DEFAULT_CFG,
    questions_path: Path,
    traps_path: Path | None = None,
    clusters_path: Path | None = None,
    mode: str = "dev",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    out_dir: Path = Path("results/ablation"),
    runs_dir: Path = Path("runs"),
    allow_unfrozen: bool = False,
    dry_run: bool = False,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    """Execute dev dry-run or single-shot frozen test ablation across rows and seeds."""
    if mode == "test":
        lock_file = lock_path or (out_dir / "test_run_lock.json")
        if lock_file.exists():
            raise RuntimeError(
                f"Test set was already evaluated ({lock_file}). Refusing to run test more than once."
            )

    readiness = check_readiness(
        row_configs,
        default_cfg=default_cfg,
        require_frozen_dev=(mode == "test" and not allow_unfrozen),
    )
    if dry_run:
        return {"mode": mode, "dry_run": True, "readiness": readiness}
    if not readiness["all_ready"]:
        not_ready = [r for r in readiness["rows"] if not r["ready"]]
        raise RuntimeError(f"Ablation rows not ready: {not_ready}")

    items = load_eval_items(questions_path)
    traps = load_trap_items(traps_path) if traps_path and traps_path.exists() else []
    cluster_map = load_near_dup_map(clusters_path)

    base_cfg = load_config(row_configs[0], default=default_cfg)
    store = Store.from_jsonl(base_cfg["corpus"]["messages"])
    personas: dict[str, Principal] = {
        k: Principal(v["user_id"], v["role"], frozenset(v.get("departments", ())))
        for k, v in (base_cfg.get("personas") or {}).items()
    }
    org_path = base_cfg.get("access", {}).get("org")
    if not personas and org_path and Path(org_path).exists():
        personas = {k: v.to_principal() for k, v in load_org_policy(org_path).personas.items()}
    exec_principal = next(
        (p for p in personas.values() if p.role == "executive"),
        Principal("ceo@enron.com", "executive"),
    )

    per_seed_rows: list[dict[str, Any]] = []
    pooled_outcomes: dict[str, list[QuestionOutcome]] = {}
    run_ids: list[str] = []

    for rpath in row_configs:
        cfg = load_config(rpath, default=default_cfg)
        ab = cfg.get("ablation", {})
        row_id = str(ab.get("row", rpath.stem))
        role = str(ab.get("role", ""))
        pooled_outcomes[row_id] = []

        for seed in seeds:
            set_seed(seed)
            pipe = build_pipeline(cfg, store=store)
            preds: list[dict[str, Any]] = []
            outcomes, metrics = evaluate_pipeline_on_items(
                pipe,
                items,
                principal=exec_principal,
                traps=traps,
                personas=personas,
                cluster_map=cluster_map,
                predictions_out=preds,
            )
            if seed == seeds[0]:
                pooled_outcomes[row_id] = outcomes
            else:
                # Average per-question outcomes across seeds for paired tests (same qid set)
                prev = {o.qid: o for o in pooled_outcomes[row_id]}
                merged: list[QuestionOutcome] = []
                n_s = seeds.index(seed) + 1
                for o in outcomes:
                    p = prev[o.qid]
                    merged.append(
                        QuestionOutcome(
                            qid=o.qid,
                            qtype=o.qtype,
                            intent=o.intent,
                            recall_at_1=_running_avg(p.recall_at_1, o.recall_at_1, n_s),
                            recall_at_5=_running_avg(p.recall_at_5, o.recall_at_5, n_s),
                            recall_at_10=_running_avg(p.recall_at_10, o.recall_at_10, n_s),
                            mrr_at_10=_running_avg(p.mrr_at_10, o.mrr_at_10, n_s),
                            ta_at_1=_running_avg(p.ta_at_1, o.ta_at_1, n_s),
                            stale_at_1=_running_avg(p.stale_at_1, o.stale_at_1, n_s),
                            future_at_1=_running_avg(p.future_at_1, o.future_at_1, n_s),
                            pred_changed=o.pred_changed,
                            gold_changed=o.gold_changed,
                            found=o.found,
                            retrieval_ms=o.retrieval_ms,
                        )
                    )
                pooled_outcomes[row_id] = merged

            run_dir = _write_run_record(
                runs_dir,
                row_id=row_id,
                seed=seed,
                cfg=cfg,
                metrics=metrics,
                mode=mode,
                predictions=preds,
            )
            run_ids.append(run_dir.name)
            per_seed_rows.append({"row": row_id, "role": role, "seed": seed, **metrics})

    eval_cfg = base_cfg.get("eval", {})
    verdicts = judge_hypotheses(
        pooled_outcomes,
        n_resamples=int(eval_cfg.get("bootstrap_resamples", 10_000)),
        ci=float(eval_cfg.get("ci", 0.95)),
        seed=int(base_cfg.get("seed", 42)),
    )
    write_ablation_outputs(per_seed_rows, verdicts, out_dir=out_dir)

    if mode == "test":
        lock_file = lock_path or (out_dir / "test_run_lock.json")
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        lock_file.write_text(
            json.dumps(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "commit": _git_commit(),
                    "run_ids": run_ids,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return {
        "mode": mode,
        "dry_run": False,
        "readiness": readiness,
        "run_ids": run_ids,
        "verdicts": verdicts,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["dev", "test"], default="dev")
    ap.add_argument("--once", action="store_true", help="enforce single frozen-test execution lock")
    ap.add_argument("--dry-run", action="store_true", help="verify readiness without running test")
    ap.add_argument("--ablation-dir", default=str(ABLATION_DIR))
    ap.add_argument("--default-cfg", default=str(DEFAULT_CFG))
    ap.add_argument("--questions", help="EvalItem JSONL (defaults to questions/{dev,test}.jsonl)")
    ap.add_argument("--traps", default="questions/traps.jsonl")
    ap.add_argument("--clusters", default="data/interim/near_dup_clusters.parquet")
    ap.add_argument("--out-dir", default="results/ablation")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--allow-unfrozen", action="store_true")
    args = ap.parse_args(argv)

    if args.mode == "test" and not args.once and not args.dry_run:
        ap.error("--mode test requires --once (to prevent accidental multiple test runs)")

    row_configs = discover_row_configs(args.ablation_dir)
    q_path = Path(args.questions) if args.questions else Path(f"questions/{args.mode}.jsonl")
    t0 = time.perf_counter()

    try:
        res = run_ablation(
            row_configs=row_configs,
            default_cfg=Path(args.default_cfg),
            questions_path=q_path,
            traps_path=Path(args.traps) if args.traps else None,
            clusters_path=Path(args.clusters) if args.clusters else None,
            mode=args.mode,
            out_dir=Path(args.out_dir),
            runs_dir=Path(args.runs_dir),
            allow_unfrozen=args.allow_unfrozen,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
