"""Blind cross-annotation & Cohen's kappa helper for #10 (15-item overlaps in the review ring).

Trap items in a draft file are skipped: the overlap is about qtype and the gold version.

Prepare a blind 15-item subset (hiding qtype, versions, support_ids, and notes):

    python -m orgmemory.labels.cross_annotate prepare --input questions/qesem.jsonl \\
        --blind-out data/interim/blind_15.jsonl --sheet-out data/interim/blind_15.md

Score independent labels with #8 validation + Cohen's kappa on ``changed`` + exact ``gold()``:

    python -m orgmemory.labels.cross_annotate score --ref questions/qesem.jsonl \\
        --second data/interim/eldar_blind_15.jsonl --splits splits/enron_groups.csv.gz
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from orgmemory.labels.eval_items import (
    cross_annotation_agreement,
    export_blind_items,
    load_eval_items,
    load_records,
    load_splits,
    validate_file,
)
from orgmemory.schemas import EvalItem
from orgmemory.store import Store


def answerable_items(path: str | Path) -> list[EvalItem]:
    """The standard / changed / unanswerable items of a draft file; trap items are left out."""
    return [rec.item for rec in load_records(path) if isinstance(rec.item, EvalItem)]


def sample_for_cross_annotation(
    items: Sequence[EvalItem],
    *,
    n: int = 15,
    seed: int = 42,
) -> list[EvalItem]:
    """Deterministically draw ``n`` items stratified proportionally by ``qtype``."""
    if n <= 0:
        raise ValueError("n must be positive")
    if n >= len(items):
        return sorted(items, key=lambda it: it.qid)

    rng = random.Random(seed)
    buckets: dict[str, list[EvalItem]] = defaultdict(list)
    for it in sorted(items, key=lambda x: x.qid):
        buckets[it.qtype].append(it)
    for group in buckets.values():
        rng.shuffle(group)

    # Largest-remainder quota allocation across present qtypes
    total = len(items)
    raw_quotas = {qt: len(grp) * n / total for qt, grp in buckets.items()}
    counts = {qt: int(q) for qt, q in raw_quotas.items()}
    remainder = n - sum(counts.values())
    for qt in sorted(raw_quotas, key=lambda k: (raw_quotas[k] - counts[k], k), reverse=True):
        if remainder == 0:
            break
        if counts[qt] < len(buckets[qt]):
            counts[qt] += 1
            remainder -= 1

    picked: list[EvalItem] = []
    for qt in sorted(buckets):
        picked.extend(buckets[qt][: counts[qt]])
    return sorted(picked, key=lambda it: it.qid)


def render_blind_worksheet(items: Sequence[EvalItem]) -> str:
    """Render a blind Markdown worksheet without gold labels for independent second annotation."""
    lines = [
        f"# Blind cross-annotation worksheet ({len(items)} items)",
        "",
        "Label each item independently from the Enron corpus without looking at the original labels.",
        "Record `qtype` (`standard` | `changed` | `unanswerable`), `versions` (`doc_id` + UTC date),",
        "and `support_ids` in your output JSONL.",
        "",
    ]
    for idx, it in enumerate(items, 1):
        lines += [
            f"## {idx}. `{it.qid}` (`{it.split}` · intent=`{it.intent}`)",
            f"- **Question:** {it.question}",
            f"- **Window:** `{it.window.start.isoformat()}` .. `{it.window.end.isoformat()}`",
            "- **Your qtype:** `[ ] standard  [ ] changed  [ ] unanswerable`",
            "- **Your versions (`doc_id`, UTC `date`):**",
            "- **Your `support_ids` / `group_ids`:**",
            "",
        ]
    return "\n".join(lines)


def prepare_blind_package(
    input_path: str | Path,
    blind_jsonl_path: str | Path,
    worksheet_md_path: str | Path | None = None,
    *,
    n: int = 15,
    seed: int = 42,
) -> list[EvalItem]:
    """Sample ``n`` items and export blind JSONL + optional Markdown worksheet."""
    items = answerable_items(input_path)
    subset = sample_for_cross_annotation(items, n=n, seed=seed)
    export_blind_items(subset, blind_jsonl_path)
    if worksheet_md_path is not None:
        out_md = Path(worksheet_md_path)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_blind_worksheet(subset), encoding="utf-8", newline="\n")
    return subset


def score_cross_annotation(
    ref_path: str | Path,
    second_path: str | Path,
    *,
    splits_path: str | Path | None = "splits/enron_groups.csv.gz",
    messages_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate both JSONL files and compute Cohen's kappa + exact ``gold()`` agreement."""
    group_splits = (
        load_splits(splits_path) if splits_path and Path(splits_path).exists() else None
    )
    store = Store.from_jsonl(messages_path) if messages_path else None

    for label, path in (("reference", ref_path), ("second", second_path)):
        rep = validate_file(path, group_splits=group_splits, store=store)
        if not rep.ok:
            joined = "; ".join(rep.errors)
            raise ValueError(f"{label} file {path} failed validation: {joined}")

    ref_items = answerable_items(ref_path)
    sec_items = load_eval_items(second_path)
    summary = cross_annotation_agreement(ref_items, sec_items)

    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="sample blind subset and hide answers/labels")
    prep.add_argument("--input", required=True, help="teammate's EvalItem JSONL")
    prep.add_argument("--blind-out", required=True, help="output blind JSONL path")
    prep.add_argument("--sheet-out", help="optional output Markdown worksheet path")
    prep.add_argument("--n", type=int, default=15)
    prep.add_argument("--seed", type=int, default=42)

    sc = sub.add_parser("score", help="validate both label files and compute Cohen's kappa")
    sc.add_argument("--ref", required=True, help="first annotator's JSONL")
    sc.add_argument("--second", required=True, help="second annotator's blind-labeled JSONL")
    sc.add_argument("--splits", default="splits/enron_groups.csv.gz")
    sc.add_argument("--messages", help="optional Store JSONL for corpus/date validation")
    sc.add_argument("--report", help="optional JSON output path")

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        subset = prepare_blind_package(
            args.input,
            args.blind_out,
            args.sheet_out,
            n=args.n,
            seed=args.seed,
        )
        print(f"Exported {len(subset)} blind items -> {args.blind_out}")
        return 0

    try:
        summary = score_cross_annotation(
            args.ref,
            args.second,
            splits_path=args.splits,
            messages_path=args.messages,
            report_path=args.report,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
