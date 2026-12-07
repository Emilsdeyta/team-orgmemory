"""Build L1-L4 training/val labels with strict split and guard enforcement (issue #11).

    python -m orgmemory.labels.build_labels

Writes:
  * ``data/labels/l1_{train,val}.jsonl``  (question->reply + other-group BM25 negatives)
  * ``data/labels/l2_{train,val}.jsonl``  (non-generic subject->body, capped to |L1|)
  * ``data/labels/l3_{train,val}.jsonl``  (QMSum official train/val splits, when present)
  * ``data/labels/l4_{train,val}.jsonl``  (temporal triples for m2_time)
  * ``data/interim/handcheck_l1_200.md``  (200 sampled L1 pairs for precision check)
  * ``results/enron_stats/label_counts.json``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from orgmemory.labels.eval_items import load_splits
from orgmemory.labels.qa_pairs import (
    L1Pair,
    build_l1_pairs,
    export_l1_handcheck,
    load_precomputed_negatives,
)
from orgmemory.labels.qmsum import L3Pair, extract_qmsum_pairs, load_qmsum_file
from orgmemory.labels.subject_body import L2Pair, build_l2_pairs, write_jsonl
from orgmemory.labels.temporal import L4Triple, build_l4_triples


class LabelLeakageError(RuntimeError):
    """Raised when any val/test or guarded doc/group leaks into a label split."""


def load_guarded_ids(path: str | Path) -> set[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing guarded doc_ids file {p!r}. Run `make guard` after #10 freezes before building labels."
        )
    return {line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}


def assert_no_label_leakage(
    l1: Sequence[L1Pair],
    l2: Sequence[L2Pair],
    l4: Sequence[L4Triple],
    *,
    doc_to_group: Mapping[str, str],
    group_splits: Mapping[str, str],
    guarded_doc_ids: Iterable[str],
    expected_split: str,
) -> None:
    """Assert zero guarded, cross-split, or same-group-negative leakage in Enron L1/L2/L4."""
    guarded = set(guarded_doc_ids)

    def _check_doc(did: str, context: str) -> None:
        if did in guarded:
            raise LabelLeakageError(f"{context}: guarded doc_id {did} leaked into {expected_split}")
        gid = doc_to_group.get(did)
        if gid is None:
            raise LabelLeakageError(f"{context}: doc_id {did} missing group_id")
        sp = group_splits.get(gid)
        if sp != expected_split:
            raise LabelLeakageError(
                f"{context}: doc_id {did} (group {gid}) is in split {sp!r}, expected {expected_split!r}"
            )

    for p in l1:
        _check_doc(p.query_doc_id, f"{p.label_id}.query")
        _check_doc(p.pos_doc_id, f"{p.label_id}.pos")
        forbidden = {p.query_group_id, p.pos_group_id}
        for nid in p.neg_doc_ids:
            _check_doc(nid, f"{p.label_id}.neg")
            if doc_to_group[nid] in forbidden:
                raise LabelLeakageError(
                    f"{p.label_id}.neg: negative {nid} shares group {doc_to_group[nid]} with positive"
                )

    for p in l2:
        _check_doc(p.pos_doc_id, f"{p.label_id}.pos")

    for t in l4:
        _check_doc(t.pos_doc_id, f"{t.label_id}.pos")
        for neg in t.negatives:
            _check_doc(neg.doc_id, f"{t.label_id}.neg({neg.kind})")


def build_all_labels(
    *,
    clean_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    guarded_doc_ids: Iterable[str],
    neighbours_df: pd.DataFrame | None = None,
    dup_df: pd.DataFrame | None = None,
    bm25_negatives: Mapping[str, Sequence[str]] | None = None,
    qmsum_dir: Path | None = None,
    out_dir: Path = Path("data/labels"),
    handcheck_path: Path | None = Path("data/interim/handcheck_l1_200.md"),
    counts_path: Path | None = Path("results/enron_stats/label_counts.json"),
    include_requests: bool = False,
    auto_requests_below: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full L1-L4 build, enforce leakage guards, write JSONLs, and return counts."""
    guarded = set(guarded_doc_ids)
    doc_to_group = threads_df.set_index("doc_id")["group_id"].astype(str).to_dict()

    splits = ("train", "val")
    l1_all = build_l1_pairs(
        clean_df,
        threads_df,
        group_splits,
        guarded_doc_ids=guarded,
        neighbours_df=neighbours_df,
        dup_df=dup_df,
        bm25_negatives=bm25_negatives,
        splits=splits,
        include_requests=include_requests,
    )
    l1_train = [p for p in l1_all if p.split == "train"]
    l1_val = [p for p in l1_all if p.split == "val"]

    # Fallback rule (A-data-evaluation §9): widen L1 with request sentences if L1 + L2 < 10,000
    l2_pre = build_l2_pairs(
        clean_df,
        threads_df,
        group_splits,
        guarded_doc_ids=guarded,
        splits=splits,
        max_per_split={"train": len(l1_train), "val": len(l1_val)},
        seed=seed,
    )
    l2_train_pre = [p for p in l2_pre if p.split == "train"]
    used_requests = include_requests
    below_min = (len(l1_train) + len(l2_train_pre)) < auto_requests_below
    if not include_requests and auto_requests_below > 0 and below_min:
        l1_req = build_l1_pairs(
            clean_df,
            threads_df,
            group_splits,
            guarded_doc_ids=guarded,
            neighbours_df=neighbours_df,
            dup_df=dup_df,
            bm25_negatives=bm25_negatives,
            splits=splits,
            include_requests=True,
        )
        if len([p for p in l1_req if p.split == "train"]) > len(l1_train):
            l1_all = l1_req
            l1_train = [p for p in l1_all if p.split == "train"]
            l1_val = [p for p in l1_all if p.split == "val"]
            used_requests = True

    l2_all = build_l2_pairs(
        clean_df,
        threads_df,
        group_splits,
        guarded_doc_ids=guarded,
        splits=splits,
        max_per_split={"train": len(l1_train), "val": len(l1_val)},
        seed=seed,
    )
    l2_train = [p for p in l2_all if p.split == "train"]
    l2_val = [p for p in l2_all if p.split == "val"]

    l4_all = build_l4_triples(
        l1_all,
        clean_df,
        threads_df,
        group_splits,
        guarded_doc_ids=guarded,
    )
    l4_train = [t for t in l4_all if t.split == "train"]
    l4_val = [t for t in l4_all if t.split == "val"]

    assert_no_label_leakage(
        l1_train,
        l2_train,
        l4_train,
        doc_to_group=doc_to_group,
        group_splits=group_splits,
        guarded_doc_ids=guarded,
        expected_split="train",
    )
    assert_no_label_leakage(
        l1_val,
        l2_val,
        l4_val,
        doc_to_group=doc_to_group,
        group_splits=group_splits,
        guarded_doc_ids=guarded,
        expected_split="val",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(l1_train, out_dir / "l1_train.jsonl")
    write_jsonl(l1_val, out_dir / "l1_val.jsonl")
    write_jsonl(l2_train, out_dir / "l2_train.jsonl")
    write_jsonl(l2_val, out_dir / "l2_val.jsonl")
    write_jsonl(l4_train, out_dir / "l4_train.jsonl")
    write_jsonl(l4_val, out_dir / "l4_val.jsonl")

    l3_train: list[L3Pair] = []
    l3_val: list[L3Pair] = []
    qmsum_available = False
    if qmsum_dir is not None and qmsum_dir.is_dir():
        for sp, target in (("train", l3_train), ("val", l3_val)):
            candidates = [qmsum_dir / f"{sp}.jsonl", qmsum_dir / "ALL" / "jsonl" / f"{sp}.jsonl"]
            found = next((p for p in candidates if p.exists()), None)
            if found is not None:
                qmsum_available = True
                target.extend(extract_qmsum_pairs(load_qmsum_file(found), split=sp))
        if qmsum_available:
            write_jsonl(l3_train, out_dir / "l3_train.jsonl")
            write_jsonl(l3_val, out_dir / "l3_val.jsonl")

    if handcheck_path is not None and l1_train:
        export_l1_handcheck(l1_train, handcheck_path, n=200, seed=seed)

    summary: dict[str, Any] = {
        "guarded_doc_ids": len(guarded),
        "include_requests": used_requests,
        "L1": {"train": len(l1_train), "val": len(l1_val)},
        "L2": {"train": len(l2_train), "val": len(l2_val)},
        "L3_qmsum": {"available": qmsum_available, "train": len(l3_train), "val": len(l3_val)},
        "L4": {
            "train": len(l4_train),
            "val": len(l4_val),
            "train_stale_negatives": sum(sum(n.kind == "stale" for n in t.negatives) for t in l4_train),
            "train_future_negatives": sum(sum(n.kind == "future" for n in t.negatives) for t in l4_train),
            "train_other_negatives": sum(
                sum(n.kind == "other_group" for n in t.negatives) for t in l4_train
            ),
        },
        "L1_plus_L2_train": len(l1_train) + len(l2_train),
        "clears_10k_brief_minimum": (len(l1_train) + len(l2_train)) >= 10_000,
        "leakage_checks_passed": True,
    }
    if counts_path is not None:
        counts_path.parent.mkdir(parents=True, exist_ok=True)
        counts_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clean", default="data/interim/clean.parquet")
    ap.add_argument("--threads", default="data/interim/threads.parquet")
    ap.add_argument("--neighbours", default="data/interim/neighbours.parquet")
    ap.add_argument("--clusters", default="data/interim/near_dup_clusters.parquet")
    ap.add_argument("--splits", default="splits/enron_groups.csv.gz")
    ap.add_argument("--guarded", default="data/interim/guarded_doc_ids.txt")
    ap.add_argument("--bm25-negatives", help="optional #5 BM25 negatives JSONL/Parquet")
    ap.add_argument("--qmsum-dir", default="data/raw/qmsum")
    ap.add_argument("--out-dir", default="data/labels")
    ap.add_argument("--handcheck", default="data/interim/handcheck_l1_200.md")
    ap.add_argument("--counts", default="results/enron_stats/label_counts.json")
    ap.add_argument("--include-requests", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    for req in (args.clean, args.threads, args.splits, args.guarded):
        if not Path(req).exists():
            raise FileNotFoundError(
                f"Missing required input {req!r}. Build interim data and run `make guard` first."
            )

    clean_df = pd.read_parquet(
        args.clean, columns=["doc_id", "date", "sender", "to", "cc", "subject", "body"]
    )
    threads_df = pd.read_parquet(
        args.threads, columns=["doc_id", "parent_id", "link_rule", "thread_id", "group_id"]
    )
    nbrs_df = pd.read_parquet(args.neighbours) if Path(args.neighbours).exists() else None
    dup_df = pd.read_parquet(args.clusters) if Path(args.clusters).exists() else None
    group_splits = load_splits(args.splits)
    guarded = load_guarded_ids(args.guarded)
    bm25_negs = load_precomputed_negatives(args.bm25_negatives) if args.bm25_negatives else None

    summary = build_all_labels(
        clean_df=clean_df,
        threads_df=threads_df,
        group_splits=group_splits,
        guarded_doc_ids=guarded,
        neighbours_df=nbrs_df,
        dup_df=dup_df,
        bm25_negatives=bm25_negs,
        qmsum_dir=Path(args.qmsum_dir) if args.qmsum_dir else None,
        out_dir=Path(args.out_dir),
        handcheck_path=Path(args.handcheck) if args.handcheck else None,
        counts_path=Path(args.counts) if args.counts else None,
        include_requests=args.include_requests,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
