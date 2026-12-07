"""Run the leakage guard on frozen dev/test/trap questions and record exact counts (guard step).

    python -m orgmemory.ingest.run_guard

Validates the frozen question files (``questions/dev.jsonl``, ``questions/test.jsonl``, and
optional ``questions/traps.jsonl``), runs ``orgmemory.ingest.split.guard`` over all cited
``doc_id``s, verifies zero leakage into the remaining training set, writes:
  * ``data/interim/guarded_doc_ids.txt`` (one excluded ``doc_id`` per line, for #11)
  * ``results/enron_stats/guard_counts.json`` (committed counts for DATA.md and the paper)
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from orgmemory.ingest.split import guard
from orgmemory.labels.eval_items import (
    load_records,
    load_splits,
    validate_records,
)
from orgmemory.store import Store

_DATA_MD_START = "<!-- guard-stats:start -->"
_DATA_MD_END = "<!-- guard-stats:end -->"


def collect_cited_doc_ids(question_files: Sequence[Path]) -> tuple[dict[str, dict[str, int]], set[str]]:
    """Load question JSONLs and return (question counts per set, all cited doc_ids)."""
    counts: dict[str, dict[str, int]] = {}
    cited: set[str] = set()
    for path in question_files:
        if not path.exists():
            continue
        recs = load_records(path)
        by_type = {"standard": 0, "changed": 0, "unanswerable": 0, "trap": 0}
        for rec in recs:
            by_type[rec.item.qtype] += 1
            cited.update(rec.item.relevant_ids())
        counts[path.stem] = {**by_type, "total": len(recs)}
    return counts, cited


def run_guard(
    question_files: Sequence[Path],
    *,
    threads_df: pd.DataFrame,
    nbrs_df: pd.DataFrame,
    dup_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    store: Store | None = None,
) -> tuple[set[str], dict[str, Any]]:
    """Validate frozen question sets, compute ``split.guard`` exclusions, and verify zero leakage."""
    seen_qids: set[str] = set()
    all_recs = []
    for path in question_files:
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen question file: {path}")
        recs = load_records(path)
        stem = path.stem.lower()
        exp_split = "val" if stem == "dev" else ("test" if stem == "test" else None)
        rep = validate_records(
            recs,
            expected_split=exp_split,
            group_splits=group_splits,
            store=store,
            seen_qids=seen_qids,
        )
        if not rep.ok:
            raise ValueError(f"{path} failed validation: {'; '.join(rep.errors)}")
        all_recs.extend(recs)

    q_counts, cited = collect_cited_doc_ids(question_files)
    removed_all = guard(cited, threads_df, nbrs_df, dup_df)

    thr = threads_df[["doc_id", "thread_id", "group_id"]].copy()
    thr["split"] = thr["group_id"].map(group_splits)
    train_thr = thr[thr["split"] == "train"]
    train_docs = set(train_thr["doc_id"])

    removed_train_docs = removed_all & train_docs
    remaining_train_docs = train_docs - removed_all

    # Leakage verification against remaining training documents
    cited_thr = thr[thr["doc_id"].isin(cited)]
    cited_threads = set(cited_thr["thread_id"])
    cited_groups = set(cited_thr["group_id"])
    dup_idx = dup_df.set_index("doc_id")["cluster_id"]
    removed_clusters = set(dup_idx.reindex(list(removed_all)).dropna())

    rem_thr = train_thr[train_thr["doc_id"].isin(remaining_train_docs)]
    rem_clusters = set(dup_idx.reindex(list(remaining_train_docs)).dropna())

    if remaining_train_docs & cited:
        raise AssertionError("Leakage check failed: cited doc_id still in remaining train docs")
    if set(rem_thr["thread_id"]) & cited_threads:
        raise AssertionError("Leakage check failed: cited thread_id still in remaining train docs")
    if set(rem_thr["group_id"]) & cited_groups:
        raise AssertionError("Leakage check failed: cited group_id still in remaining train docs")
    if rem_clusters & removed_clusters:
        raise AssertionError("Leakage check failed: near-duplicate cluster still in remaining train docs")

    removed_train_thr = train_thr[train_thr["doc_id"].isin(removed_train_docs)]
    summary: dict[str, Any] = {
        "questions": q_counts,
        "cited_doc_ids": len(cited),
        "guarded_total_docs": len(removed_all),
        "train_docs_total": len(train_docs),
        "train_docs_removed": len(removed_train_docs),
        "train_docs_remaining": len(remaining_train_docs),
        "train_share_removed": round(len(removed_train_docs) / len(train_docs), 4) if train_docs else 0.0,
        "train_groups_removed": int(removed_train_thr["group_id"].nunique()),
        "train_threads_removed": int(removed_train_thr["thread_id"].nunique()),
        "leakage_checks_passed": True,
    }
    return removed_all, summary


def format_guard_markdown(summary: Mapping[str, Any]) -> str:
    """Render exact guard & frozen question-set counts as a Markdown block for DATA.md."""
    q = summary["questions"]
    lines = [
        _DATA_MD_START,
        f"- **Leakage guard run result:** `{summary['cited_doc_ids']:,}` cited `doc_id`s expanded to "
        f"`{summary['guarded_total_docs']:,}` guarded messages; "
        f"**`{summary['train_docs_removed']:,}`** of `{summary['train_docs_total']:,}` training messages "
        f"(`{summary['train_share_removed']:.2%}`, covering `{summary['train_groups_removed']:,}` train "
        f"groups and `{summary['train_threads_removed']:,}` train threads) were removed from all training "
        f"labels, leaving `{summary['train_docs_remaining']:,}` clean training messages "
        f"(leakage check: `{'passed' if summary['leakage_checks_passed'] else 'failed'}`).",
        "",
        "| Frozen set | standard | changed | unanswerable | trap | total |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in sorted(q):
        row = q[name]
        lines.append(
            f"| {name} | {row['standard']} | {row['changed']} | {row['unanswerable']} | "
            f"{row['trap']} | {row['total']} |"
        )
    lines.append(_DATA_MD_END)
    return "\n".join(lines)


def update_data_md(data_md_path: Path, summary: Mapping[str, Any]) -> None:
    """Insert or replace the guard-stats block in DATA.md with exact script-derived counts."""
    text = data_md_path.read_text(encoding="utf-8")
    block = format_guard_markdown(summary)
    if _DATA_MD_START in text and _DATA_MD_END in text:
        before, rest = text.split(_DATA_MD_START, 1)
        _, after = rest.split(_DATA_MD_END, 1)
        updated = before + block + after
    else:
        anchor = "The number removed is recorded here."
        if anchor in text:
            updated = text.replace(anchor, anchor + "\n\n" + block, 1)
        else:
            updated = text.rstrip() + "\n\n" + block + "\n"
    data_md_path.write_text(updated, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dev", default="questions/dev.jsonl")
    ap.add_argument("--test", default="questions/test.jsonl")
    ap.add_argument("--traps", default="questions/traps.jsonl")
    ap.add_argument("--threads", default="data/interim/threads.parquet")
    ap.add_argument("--neighbours", default="data/interim/neighbours.parquet")
    ap.add_argument("--clusters", default="data/interim/near_dup_clusters.parquet")
    ap.add_argument("--splits", default="splits/enron_groups.csv.gz")
    ap.add_argument("--messages", help="optional Store JSONL for full corpus/date checks")
    ap.add_argument("--out-ids", default="data/interim/guarded_doc_ids.txt")
    ap.add_argument("--counts", default="results/enron_stats/guard_counts.json")
    ap.add_argument("--update-data-md", action="store_true", help="update DATA.md with guard counts")
    ap.add_argument("--data-md", default="DATA.md")
    args = ap.parse_args(argv)

    q_files = [Path(args.dev), Path(args.test)]
    if args.traps and Path(args.traps).exists():
        q_files.append(Path(args.traps))

    for req in (*q_files, Path(args.threads), Path(args.neighbours), Path(args.clusters), Path(args.splits)):
        if not req.exists():
            raise FileNotFoundError(f"Missing required input for guard: {req}")

    threads_df = pd.read_parquet(args.threads, columns=["doc_id", "thread_id", "group_id"])
    nbrs_df = pd.read_parquet(args.neighbours, columns=["doc_id", "neighbour_ids"])
    dup_df = pd.read_parquet(args.clusters, columns=["doc_id", "cluster_id", "size"])
    group_splits = load_splits(args.splits)
    store = Store.from_jsonl(args.messages) if args.messages else None

    removed_all, summary = run_guard(
        q_files,
        threads_df=threads_df,
        nbrs_df=nbrs_df,
        dup_df=dup_df,
        group_splits=group_splits,
        store=store,
    )

    out_ids = Path(args.out_ids)
    out_ids.parent.mkdir(parents=True, exist_ok=True)
    out_ids.write_text("\n".join(sorted(removed_all)) + "\n", encoding="utf-8", newline="\n")

    counts_path = Path(args.counts)
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    if args.update_data_md:
        update_data_md(Path(args.data_md), summary)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
