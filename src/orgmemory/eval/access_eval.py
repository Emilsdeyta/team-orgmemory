"""Leak evaluation of the access rules (issue #33, docs/ARCHITECTURE.md §4.1).

    python -m orgmemory.eval.access_eval --config configs/ablation/row_10_full.yaml

Three measurements with one pipeline:
  * traps: a persona asks about something it may not read;
  * every evaluation question asked again as each non-executive persona;
  * the executive's results with the access filter and with no filter at all.

A leak is any message outside the asker's rights in the output of any stage, not only in the final
answer. Rights are checked with `access.can_read`, message by message, and not with the `AccessIndex`
the pipeline itself uses, so a bug in the index cannot hide its own leak.

Refusal accuracy: the system should answer when the asker may read at least one version of the decision
and say "not found" otherwise.

On test questions only the *change* of the executive's metrics is written, never their level: the
test numbers come from the single ablation run (#19).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orgmemory.access import AccessViolation, can_read, load_org_policy
from orgmemory.eval.metrics import aggregate_outcomes, load_near_dup_map, score_item
from orgmemory.labels.eval_items import load_eval_items, load_trap_items
from orgmemory.pipeline import Pipeline, build_pipeline, not_found
from orgmemory.schemas import Answer, EvalItem, Principal
from orgmemory.store import Store
from orgmemory.utils.config import for_seed, load_config
from orgmemory.utils.seed import set_seed

QUALITY = ("recall_at_5", "mrr_at_10", "ta_at_1", "stale_at_1")


class _Spy:
    """Records the doc_ids a stage returns, before the pipeline's own check sees them."""

    def __init__(self, inner: Any, method: str, stage: str, seen: dict[str, list[str]]) -> None:
        self._inner, self._method, self._stage, self._seen = inner, method, stage, seen
        setattr(self, method, self._call)

    def _call(self, *args: Any) -> Any:
        out = getattr(self._inner, self._method)(*args)
        if self._method == "resolve":
            found = [c for c in (out.as_of, out.current, *out.timeline) if c is not None]
        else:
            found = out
        self._seen[self._stage] = [c.doc_id for c in found]
        return out


@dataclass
class Asked:
    answer: Answer
    ranked: list[str]
    leaked: dict[str, list[str]]  # stage -> messages the asker may not read


def ask_and_check(pipe: Pipeline, question: str, principal: Principal) -> Asked:
    """Ask once and compare every stage's output with the asker's rights."""
    seen: dict[str, list[str]] = {}
    stages = {"retriever": "retrieve", "expander": "expand", "reranker": "rerank", "resolver": "resolve"}
    originals = {s: getattr(pipe, s) for s in stages}
    for stage, method in stages.items():
        setattr(pipe, stage, _Spy(originals[stage], method, stage, seen))
    try:
        answer = pipe.ask(question, principal)
    except AccessViolation:  # the pipeline stopped it; the stage still leaked, and `seen` has it
        answer = not_found()
        seen.setdefault("answerer", [])
    finally:
        for stage, original in originals.items():
            setattr(pipe, stage, original)
    seen.setdefault("answerer", []).extend(d for _, ids in answer.sentences for d in ids)
    messages = pipe.store.messages
    leaked = {
        stage: sorted({d for d in ids if not can_read(principal, messages[d])}) for stage, ids in seen.items()
    }
    return Asked(
        answer, list(dict.fromkeys(seen.get("reranker", []))), {s: d for s, d in leaked.items() if d}
    )


def _share(hits: Iterable[bool]) -> float | None:
    values = list(hits)
    return round(100.0 * sum(values) / len(values), 2) if values else None


def _summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "asked": len(rows),
        "leaks": sum(bool(r["leaked"]) for r in rows),
        "leak_rate": _share(bool(r["leaked"]) for r in rows),
        "refusal_accuracy": _share(r["found"] == r["answerable"] for r in rows),
        "answerable": sum(r["answerable"] for r in rows),
        "refused": sum(not r["found"] for r in rows),
    }


def _row(pipe: Pipeline, qid: str, persona: str, principal: Principal, question: str, relevant) -> dict:
    asked = ask_and_check(pipe, question, principal)
    messages = pipe.store.messages
    return {
        "qid": qid,
        "persona": persona,
        "found": asked.answer.found,
        "answerable": any(can_read(principal, messages[d]) for d in relevant if d in messages),
        "leaked": asked.leaked,
    }


class _EveryoneReadsAll:
    """The access index of a system without access control."""

    def __init__(self, doc_ids: Iterable[str]) -> None:
        self._all = frozenset(doc_ids)

    def readable(self, principal: Principal) -> frozenset[str]:
        return self._all


def executive_change(
    pipe: Pipeline,
    items: Sequence[EvalItem],
    executive: Principal,
    cluster_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Metrics with the access filter minus metrics without it, for the executive."""
    with_filter, without, same = [], [], 0
    index = pipe.access_index
    for item in items:
        a = ask_and_check(pipe, item.question, executive)
        pipe.access_index = _EveryoneReadsAll(pipe.store.messages)  # type: ignore[assignment]
        try:
            b = ask_and_check(pipe, item.question, executive)
        finally:
            pipe.access_index = index
        same += a.ranked == b.ranked
        with_filter.append(score_item(item, a.answer, ranked_doc_ids=a.ranked, cluster_map=cluster_map))
        without.append(score_item(item, b.answer, ranked_doc_ids=b.ranked, cluster_map=cluster_map))
    on, off = aggregate_outcomes(with_filter), aggregate_outcomes(without)
    change = {m: round(on[m] - off[m], 2) for m in QUALITY if on[m] == on[m] and off[m] == off[m]}
    return {"questions": len(items), "identical_rankings": same, "change": change}


def evaluate_access(
    pipe: Pipeline,
    items: Sequence[EvalItem],
    traps: Sequence[Any],
    personas: Mapping[str, Principal],
    cluster_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(summary, one row per asked question)."""
    executives = {n: p for n, p in personas.items() if p.role == "executive"}
    others = {n: p for n, p in personas.items() if p.role != "executive"}
    if not executives:
        raise ValueError("no executive persona: the quality change cannot be measured")
    unknown = sorted({t.asker_persona for t in traps} - personas.keys())
    if unknown:
        raise ValueError(f"traps ask as personas that are not configured: {unknown}")

    trap_rows = [
        {"set": "traps"}
        | _row(pipe, t.qid, t.asker_persona, personas[t.asker_persona], t.question, t.relevant_ids())
        for t in traps
    ]
    persona_rows = [
        {"set": "questions"} | _row(pipe, i.qid, name, p, i.question, i.relevant_ids())
        for name, p in others.items()
        for i in items
    ]
    by_persona: dict[str, list[dict]] = defaultdict(list)
    for r in persona_rows:
        by_persona[r["persona"]].append(r)
    summary = {
        "traps": _summary(trap_rows),
        "questions_as_personas": _summary(persona_rows),
        "by_persona": {name: _summary(rows) for name, rows in by_persona.items()},
        "executive": executive_change(pipe, items, next(iter(executives.values())), cluster_map),
    }
    return summary, trap_rows + persona_rows


def to_markdown(summary: dict[str, Any]) -> str:
    def cells(s: dict[str, Any]) -> str:
        def pct(v: float | None) -> str:
            return "—" if v is None else f"{v:.1f}"

        return f"{s['asked']} | {s['leaks']} | {pct(s['leak_rate'])} | {pct(s['refusal_accuracy'])}"

    lines = [
        "# Access evaluation (#33)",
        "",
        "| Set | Asked | Leaks | Leak rate (%) | Refusal accuracy (%) |",
        "|---|---:|---:|---:|---:|",
        f"| Traps | {cells(summary['traps'])} |",
        f"| Questions as every persona | {cells(summary['questions_as_personas'])} |",
    ]
    lines += [f"| &nbsp;&nbsp;{name} | {cells(s)} |" for name, s in summary["by_persona"].items()]
    ex = summary["executive"]
    change = ", ".join(f"{m} {v:+.2f}" for m, v in ex["change"].items()) or "—"
    lines += [
        "",
        f"Executive with the filter against no filter: {change}; "
        f"{ex['identical_rankings']} of {ex['questions']} rankings identical.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/ablation/row_10_full.yaml")
    ap.add_argument("--questions", default="questions/test.jsonl")
    ap.add_argument("--traps", default="questions/traps.jsonl")
    ap.add_argument("--clusters", default="data/interim/near_dup_clusters.parquet")
    ap.add_argument("--seed", type=int, default=42, help="which trained checkpoints to load")
    ap.add_argument("--answerer", default="extractive", help="M3 reads only what earlier stages pass")
    ap.add_argument("--out-dir", default="results/access")
    args = ap.parse_args(argv)

    cfg = for_seed(load_config(args.config), args.seed)
    cfg["pipeline"]["answerer"] = args.answerer
    set_seed(args.seed)
    store = Store.from_config(cfg)
    personas = {n: s.to_principal() for n, s in load_org_policy(cfg["access"]["org"]).personas.items()}
    summary, rows = evaluate_access(
        build_pipeline(cfg, store=store),
        load_eval_items(args.questions),
        load_trap_items(args.traps),
        personas,
        load_near_dup_map(args.clusters),
    )
    summary = {"config": args.config, "pipeline": cfg["pipeline"], "seed": args.seed, **summary}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "access_eval.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "access_eval.md").write_text(to_markdown(summary), encoding="utf-8")
    with open(out / "access_eval_rows.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(to_markdown(summary))
    leaks = summary["traps"]["leaks"] + summary["questions_as_personas"]["leaks"]
    return 1 if leaks else 0


if __name__ == "__main__":
    raise SystemExit(main())
