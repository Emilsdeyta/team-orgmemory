"""BM25 hard negatives for the L1 labels (issue #5, consumed by #11).

    python -m orgmemory.retrieval.negatives

For every L1 question (the parent message of a quote-linked reply) BM25 ranks the corpus with the
same query text the label build uses, and keeps the best messages that are:

  * in the question's split (train negatives only from train groups, val only from val);
  * in another group: same-group messages are other versions of the answer, and stage 1 must
    retrieve every version (docs/ARCHITECTURE.md §3.5 and decision log row 6);
  * outside the content neighbours of the question and of all its quote-linked replies.

The rules are applied as a mask before ranking, so every exported negative is a real top-k hit among
the allowed messages. The label build (`labels/qa_pairs.py`) filters again, also dropping guarded
messages and near copies, which do not exist until the questions are frozen. That is why the export
keeps more than the 50 a pair needs (`--k`, default 100).

Queries are built with request sentences ("please send", "could you"), the L1 fallback that
`build_labels` switches on while L1 + L2 train is under 10,000. Its parent set includes the
question-only one, so every L1 query of either mode has an entry.

Output, one JSON object per question, sorted by `query_doc_id`:
    {"query_doc_id", "split", "query", "neg_doc_ids", "neg_scores"}
which `labels.qa_pairs.load_precomputed_negatives` reads.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from orgmemory.labels.qa_pairs import DEFAULT_MAX_NEGATIVES, L1Pair, _build_neighbour_lookup
from orgmemory.retrieval.bm25 import Bm25Retriever

DEFAULT_K = 100


@dataclass(frozen=True)
class NegativeQuery:
    """One L1 question and what its negatives may not come from."""

    query_doc_id: str
    split: str
    text: str
    exclude_groups: frozenset[str]
    exclude_docs: frozenset[str]


def quote_replies(threads_df: pd.DataFrame) -> dict[str, set[str]]:
    """Every quote-linked reply of each message, whether or not it became an L1 positive."""
    quoted = threads_df[(threads_df["link_rule"] == "quote") & threads_df["parent_id"].notna()]
    out: dict[str, set[str]] = defaultdict(set)
    for reply, parent in zip(quoted["doc_id"], quoted["parent_id"], strict=True):
        out[str(parent)].add(str(reply))
    return dict(out)


def l1_queries(
    pairs: Iterable[L1Pair],
    neighbours: Mapping[str, set[str]] | None = None,
    replies: Mapping[str, Iterable[str]] | None = None,
) -> list[NegativeQuery]:
    """One query per question message, merging the pairs of a question that has several replies.

    Besides the question and its L1 replies, `replies` (all quote-linked replies, see
    `quote_replies`) are excluded with their neighbours: a reply too short or from a non-recipient
    is no L1 positive, but its near copies may still answer the question.
    """
    neighbours = neighbours or {}
    replies = replies or {}
    by_parent: dict[str, list[L1Pair]] = defaultdict(list)
    for p in pairs:
        by_parent[p.query_doc_id].append(p)

    out = []
    for parent_id in sorted(by_parent):
        group = by_parent[parent_id]
        first = group[0]
        if any(p.query != first.query or p.split != first.split for p in group):
            raise ValueError(f"{parent_id}: L1 pairs of one question disagree on query text or split")
        docs = {parent_id, *(p.pos_doc_id for p in group), *map(str, replies.get(parent_id, ()))}
        excluded = set(docs)
        for d in docs:
            excluded |= neighbours.get(d, set())
        out.append(
            NegativeQuery(
                query_doc_id=parent_id,
                split=first.split,
                text=first.query,
                exclude_groups=frozenset({first.query_group_id, *(p.pos_group_id for p in group)}),
                exclude_docs=frozenset(excluded),
            )
        )
    return out


def mine_negatives(
    retriever: Bm25Retriever,
    queries: Iterable[NegativeQuery],
    doc_groups: Mapping[str, str],
    group_splits: Mapping[str, str],
    k: int = DEFAULT_K,
) -> Iterator[dict]:
    """BM25 top-k allowed messages per query, best first; a message must share a word with it.

    `doc_groups` and `group_splits` are the ones the label build checks against (threads.parquet and
    the frozen split), not the store's copies, so the two can never disagree. A message missing from
    either is never a negative.
    """
    index = retriever.index
    groups = [doc_groups.get(d) for d in index.doc_ids]
    group_code, group_names = pd.factorize(pd.Series(groups, dtype="object"), use_na_sentinel=True)
    group_pos = {g: i for i, g in enumerate(group_names)}
    doc_split = np.array([group_splits.get(g, "") if g is not None else "" for g in groups], dtype=object)
    doc_pos = {d: i for i, d in enumerate(index.doc_ids)}
    split_masks = {s: (doc_split == s) & (group_code >= 0) for s in set(group_splits.values())}

    for q in queries:
        allowed = split_masks.get(q.split)
        if allowed is None:
            allowed = np.zeros(len(index.doc_ids), dtype=bool)
        allowed = allowed.copy()
        bad_groups = [group_pos[g] for g in q.exclude_groups if g in group_pos]
        if bad_groups:
            allowed &= ~np.isin(group_code, bad_groups)
        bad_docs = [doc_pos[d] for d in q.exclude_docs if d in doc_pos]
        allowed[bad_docs] = False

        hits = index.top_doc_ids(retriever.chunk_scores(q.text), allowed[index.chunk_doc], k, min_score=0.0)
        yield {
            "query_doc_id": q.query_doc_id,
            "split": q.split,
            "query": q.text,
            "neg_doc_ids": [d for d, _ in hits],
            "neg_scores": [round(s, 4) for _, s in hits],
        }


def write_negatives(rows: Iterable[dict], path: str | Path) -> dict:
    """Write rows as JSONL and return counts per split."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    queries: Counter[str] = Counter()
    short: Counter[str] = Counter()
    negatives = 0
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            queries[row["split"]] += 1
            negatives += len(row["neg_doc_ids"])
            if len(row["neg_doc_ids"]) < DEFAULT_MAX_NEGATIVES:
                short[row["split"]] += 1
    return {
        "queries": dict(sorted(queries.items())),
        "negatives": negatives,
        f"queries_under_{DEFAULT_MAX_NEGATIVES}": dict(sorted(short.items())),
    }


def main(argv: list[str] | None = None) -> int:
    from orgmemory.labels.eval_items import load_splits
    from orgmemory.labels.qa_pairs import build_l1_pairs
    from orgmemory.store import Store

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--messages", default="data/interim/messages.jsonl")
    ap.add_argument("--clean", default="data/interim/clean.parquet")
    ap.add_argument("--threads", default="data/interim/threads.parquet")
    ap.add_argument("--neighbours", default="data/interim/neighbours.parquet")
    ap.add_argument("--splits", default="splits/enron_groups.csv.gz")
    ap.add_argument("--out", default="data/interim/bm25_negatives.jsonl")
    ap.add_argument("--k", type=int, default=DEFAULT_K, help="negatives kept per question")
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args(argv)

    for req in (args.messages, args.clean, args.threads, args.splits):
        if not Path(req).exists():
            raise FileNotFoundError(f"Missing input {req!r}. Run `make interim threads messages` first.")

    t0 = time.perf_counter()
    clean_df = pd.read_parquet(
        args.clean, columns=["doc_id", "date", "sender", "to", "cc", "subject", "body"]
    )
    threads_df = pd.read_parquet(
        args.threads, columns=["doc_id", "parent_id", "link_rule", "thread_id", "group_id"]
    )
    nbrs_df = pd.read_parquet(args.neighbours) if Path(args.neighbours).exists() else None
    group_splits = load_splits(args.splits)

    # The label build's own query text; max_negatives=0 skips its lexical negatives.
    pairs = build_l1_pairs(
        clean_df,
        threads_df,
        group_splits,
        neighbours_df=nbrs_df,
        splits=("train", "val"),
        include_requests=True,
        max_negatives=0,
    )
    queries = l1_queries(pairs, _build_neighbour_lookup(nbrs_df), quote_replies(threads_df))

    retriever = Bm25Retriever(Store.from_jsonl(args.messages), k1=args.k1, b=args.b)
    doc_groups = threads_df.set_index("doc_id")["group_id"].astype(str).to_dict()
    summary = write_negatives(
        mine_negatives(retriever, queries, doc_groups, group_splits, k=args.k), args.out
    )
    summary.update(out=args.out, k=args.k, seconds=round(time.perf_counter() - t0, 1))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
