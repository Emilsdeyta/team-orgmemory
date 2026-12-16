"""Retrieval numbers on the dev questions: B0-B2, M1 and M2 (issues #5, #14 and #15, H1 on dev).

    python -m orgmemory.retrieval.eval_dev --retriever bm25s
    python -m orgmemory.retrieval.eval_dev --retriever dense --dense checkpoints/m1/seed42 --name m1_s42
    python -m orgmemory.retrieval.eval_dev --retriever hybrid --m2 m2_time \\
        --m2-model checkpoints/m2_time/seed42

Recall@1/5/10 and MRR@10 over every answerable question, with the same definitions as the ablation
(`eval.metrics.score_item`: any version or support message counts, near copies count as the same
message), asked as the executive, who reads everything. The planner is the real one, but retrievers use
only the question text. With `--m2` the first `rerank.max_candidates` hits are reranked (no graph, no
resolver). Also records the latency of one query on this machine.

Refuses the test questions: every choice is made on dev (docs/ARCHITECTURE.md §7).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from orgmemory import registry
from orgmemory.eval.metrics import QuestionOutcome, aggregate_outcomes, load_near_dup_map, score_item
from orgmemory.labels.eval_items import load_eval_items
from orgmemory.pipeline import not_found
from orgmemory.retrieval.rerank import make_m2
from orgmemory.retrieval.train_data import M2_VARIANTS
from orgmemory.schemas import Candidate, EvalItem, QueryPlan
from orgmemory.store import Store
from orgmemory.utils.config import load_config

METRICS = ("recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10")


class Reranked:
    """A retriever whose hits are reordered by M2."""

    def __init__(self, retriever: Any, reranker: Any) -> None:
        self.retriever = retriever
        self.reranker = reranker

    def retrieve(self, plan: QueryPlan, readable: frozenset[str], k: int) -> list[Candidate]:
        return self.reranker.rerank(plan, self.retriever.retrieve(plan, readable, k))


def evaluate_retriever(
    retriever: Any,
    planner: Any,
    items: Sequence[EvalItem],
    readable: frozenset[str],
    *,
    k: int = 50,
    cluster_map: dict[str, str] | None = None,
) -> tuple[list[QuestionOutcome], list[float]]:
    """Per-question outcomes (retrieval part only) and the retrieval time of each question in ms."""
    outcomes, times = [], []
    if items:  # the first query pays for the readable mask and lazy loading; do not time it
        retriever.retrieve(planner.plan(items[0].question), readable, k)
    for item in items:
        plan = planner.plan(item.question)
        t0 = time.perf_counter()
        found = retriever.retrieve(plan, readable, k)
        times.append((time.perf_counter() - t0) * 1000)
        outcomes.append(
            score_item(item, not_found(), ranked_doc_ids=[c.doc_id for c in found], cluster_map=cluster_map)
        )
    return outcomes, times


def summarise(outcomes: Sequence[QuestionOutcome], times: Sequence[float]) -> dict[str, Any]:
    groups = {
        "all": outcomes,
        "standard": [o for o in outcomes if o.qtype == "standard"],
        "changed": [o for o in outcomes if o.qtype == "changed"],
    }
    out: dict[str, Any] = {"questions": sum(o.recall_at_5 is not None for o in outcomes)}
    for name, group in groups.items():
        agg = aggregate_outcomes(group)
        out[name] = {m: round(agg[m], 2) for m in METRICS if not np.isnan(agg[m])}
    out["latency_ms"] = {
        "p50": round(float(np.percentile(times, 50)), 1),
        "p95": round(float(np.percentile(times, 95)), 1),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--retriever", choices=["bm25s", "dense", "hybrid"], required=True)
    ap.add_argument("--dense", default=None, help="encoder: a model name or an M1 checkpoint")
    ap.add_argument("--m2", choices=M2_VARIANTS, default=None, help="rerank the hits with this variant")
    ap.add_argument("--m2-model", default=None, help="a model or an M2 checkpoint (default: the config's)")
    ap.add_argument("--name", default=None, help="name of the result file (default: the retriever)")
    ap.add_argument("--questions", default="questions/dev.jsonl")
    ap.add_argument("--clusters", default="data/interim/near_dup_clusters.parquet")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out-dir", default="results/retrieval_dev")
    args = ap.parse_args(argv)
    if args.m2_model and not args.m2:
        ap.error("--m2-model needs --m2, the passage format of the model")

    items = load_eval_items(args.questions)
    if any(i.split != "val" for i in items):
        ap.error(f"{args.questions} holds test questions; this script is for dev only")
    cfg = load_config(args.config)
    if args.dense:
        cfg["retrieval"]["dense"] = args.dense
    registry.load_components()
    store = Store.from_config(cfg)
    planner = registry.create("planner", cfg["pipeline"]["planner"], store, cfg)
    retriever = registry.create("retriever", args.retriever, store, cfg)
    if args.m2:
        if args.m2_model:
            cfg["rerank"]["model"] = args.m2_model
        retriever = Reranked(retriever, make_m2(store, cfg, args.m2))
    outcomes, times = evaluate_retriever(
        retriever,
        planner,
        items,
        frozenset(store.messages),
        k=args.k,
        cluster_map=load_near_dup_map(args.clusters),
    )
    name = args.name or args.retriever
    result = {
        "name": name,
        "retriever": args.retriever,
        "dense": cfg["retrieval"]["dense"] if args.retriever != "bm25s" else None,
        "m2": args.m2,
        "m2_model": (cfg["rerank"].get("model") or cfg["rerank"][args.m2]) if args.m2 else None,
        "questions_file": args.questions,
        "machine": f"{platform.system()} {platform.machine()}",
        **summarise(outcomes, times),
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
