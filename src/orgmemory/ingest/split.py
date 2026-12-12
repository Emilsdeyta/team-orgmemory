"""Frozen train / val / test split of the Enron groups, and the leakage guard (issue #3, ARCHITECTURE §3.3).

    python -m orgmemory.ingest.split [--config configs/default.yaml]

Split unit. A group (threads joined by subject and participant, #2) is not enough: the same text
reaches several mailboxes, is forwarded or re-sent under another subject, and lands in another group.
Groups joined by such a near-duplicate (cosine >= 0.9 between two messages of >= 30 words, from the
content neighbours of #9) form one unit, so a copy of a test message cannot sit in train.

Strata. A unit is flagged when one of its groups holds a change announcement (#9). Flagged and other
units are shuffled with the seed and cut by cumulative message count at the configured shares, so the
message shares hit the target and no unit is cut.

Leakage guard. Units do not hold every version of a decision, so after the questions are frozen,
``guard`` removes from training every cited message, its thread, group and near-duplicate cluster,
and its content neighbours.

Near-duplicate clusters also join messages that forward the same text whose original is not in the
corpus (that text is indexed as forwarded chunks, #4): the guard and the metrics then treat those
copies like any other near copy. Units are built from text near-duplicates only, so the split itself
does not depend on this.

Writes ``splits/enron_groups.csv.gz`` (group_id, unit_id, flagged, split) with a ``.sha256`` file,
``data/interim/near_dup_clusters.parquet`` (doc_id, cluster_id, size) and
``results/enron_stats/split_counts.json``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from orgmemory.ingest.chunk import _NOTICE, forwarded_texts
from orgmemory.utils.config import load_config

SPLITS = ("train", "val", "test")
NEAR_DUP_SIM = 0.9
NEAR_DUP_WORDS = 30


def near_dup_pairs(nbrs: pd.DataFrame, words: pd.Series, sim: float = NEAR_DUP_SIM,
                   min_words: int = NEAR_DUP_WORDS) -> pd.DataFrame:  # fmt: skip
    """(a, b) doc_id pairs among the content neighbours with cosine >= sim, both texts >= min_words."""
    long = set(words.index[words >= min_words])
    rows = [
        (d, n)
        for d, ns, ss in zip(nbrs.doc_id, nbrs.neighbour_ids, nbrs.similarity, strict=True)
        if d in long
        for n, s in zip(ns, ss, strict=True)
        if s >= sim and n in long
    ]
    return pd.DataFrame(rows, columns=["a", "b"])


def _components(keys: pd.Index, a: Iterable, b: Iterable) -> np.ndarray:
    """Connected-component label per key, for undirected edges a-b given as keys."""
    pos = pd.Series(np.arange(len(keys)), index=keys)
    i, j = pos.loc[list(a)].to_numpy(), pos.loc[list(b)].to_numpy()
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(keys), len(keys)))
    return connected_components(graph, directed=False)[1]


def clusters(doc_ids: pd.Series, pairs: pd.DataFrame) -> pd.DataFrame:
    """Near-duplicate clusters: doc_id, cluster_id (earliest-sorted member id), size."""
    keys = pd.Index(doc_ids)
    label = _components(keys, pairs.a, pairs.b)
    out = pd.DataFrame({"doc_id": keys, "label": label})
    out["cluster_id"] = out.groupby("label").doc_id.transform("min")
    out["size"] = out.groupby("label").doc_id.transform("size")
    return out[["doc_id", "cluster_id", "size"]]


MAX_LINE_DF = 15
_FWD_HEADER_LINE = re.compile(r"^\s*(?:from|to|cc|bcc|sent|date|subject)\s*:|forwarded by|-{3,}", re.I)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def forward_key(text: str, common: frozenset[str] = frozenset(), length: int = 500,
                min_chars: int = 200) -> str | None:  # fmt: skip
    """A key for forwarded text: its words without forward header lines, notice sentences and the
    lines in `common` (boilerplate seen in many forwards). The first `length` characters of what is
    left; None when that is shorter than `min_chars`.
    """
    lines = (x for x in text.splitlines() if not _FWD_HEADER_LINE.search(x) and _norm(x) not in common)
    sentences = (x for x in re.split(r"(?<=[.!?])\s+", "\n".join(lines)) if not _NOTICE.search(x))
    norm = _norm(" ".join(sentences))
    return norm[:length] if len(norm) >= min_chars else None


def common_lines(forwarded: dict[str, str], max_df: int = MAX_LINE_DF) -> frozenset[str]:
    """Normalised lines (of 3+ words) found in more than `max_df` different forwarded texts.

    Notices, signatures and letterheads repeat across unrelated forwards; real copies of one text
    are few. A broadcast forwarded by more people than `max_df` loses those lines from its key, so
    its copies may not be joined: the safe failure (a missed copy, not a false one).
    """
    df: dict[str, int] = {}
    for text in forwarded.values():
        for x in {_norm(x) for x in text.splitlines()}:
            if x.count(" ") >= 2:
                df[x] = df.get(x, 0) + 1
    return frozenset(x for x, n in df.items() if n > max_df)


def forward_pairs(forwarded: dict[str, str]) -> pd.DataFrame:
    """(a, b) pairs of messages that forward the same text: each copy is paired with the first."""
    common = common_lines(forwarded)
    by_key: dict[str, list[str]] = {}
    for d in sorted(forwarded):
        k = forward_key(forwarded[d], common)
        if k is not None:
            by_key.setdefault(k, []).append(d)
    rows = [(ds[0], d) for ds in by_key.values() for d in ds[1:]]
    return pd.DataFrame(rows, columns=["a", "b"])


def units(threads: pd.DataFrame, pairs: pd.DataFrame) -> pd.Series:
    """group_id -> unit_id: groups joined by a near-duplicate pair across them."""
    group = threads.set_index("doc_id").group_id
    groups = pd.Index(sorted(group.unique()))
    cross = pd.DataFrame({"a": group.loc[pairs.a].to_numpy(), "b": group.loc[pairs.b].to_numpy()})
    cross = cross[cross.a != cross.b]
    label = _components(groups, cross.a, cross.b)
    unit = pd.Series(groups, index=groups).groupby(label).transform("min")
    return pd.Series(unit.to_numpy(), index=groups, name="unit_id")


def assign(sizes: pd.Series, shares: dict[str, float], seed: int) -> pd.Series:
    """unit_id -> split: shuffle the units, cut by cumulative message count at the shares."""
    order = sizes.sort_index().sample(frac=1.0, random_state=seed)
    cum = order.cumsum().to_numpy() / order.sum()
    edges = np.cumsum([shares[s] for s in SPLITS])
    # a unit goes to the split in which its first message falls
    start = cum - order.to_numpy() / order.sum()
    idx = np.searchsorted(edges, start, side="right").clip(max=len(SPLITS) - 1)
    return pd.Series(np.array(SPLITS)[idx], index=order.index, name="split")


def split_groups(threads: pd.DataFrame, pairs: pd.DataFrame, flagged_groups: set[str],
                 strata: dict[str, dict[str, float]], seed: int) -> pd.DataFrame:  # fmt: skip
    """group_id, unit_id, flagged, split."""
    unit = units(threads, pairs)
    out = unit.rename_axis("group_id").reset_index()
    out["flagged"] = out.group_id.isin(flagged_groups)
    out["flagged"] = out.groupby("unit_id").flagged.transform("any")
    msgs = threads.groupby("group_id").size()
    size = (
        out.assign(n=out.group_id.map(msgs))
        .groupby("unit_id")
        .agg(n=("n", "sum"), flagged=("flagged", "first"))
    )
    parts = []
    for flag, name in ((True, "change_candidate"), (False, "other")):
        parts.append(assign(size.n[size.flagged == flag], strata[name], seed))
    out["split"] = out.unit_id.map(pd.concat(parts))
    return out.sort_values("group_id").reset_index(drop=True)


def guard(cited: Iterable[str], threads: pd.DataFrame, nbrs: pd.DataFrame, dup: pd.DataFrame) -> set[str]:
    """doc_ids to remove from every training set, given the doc_ids that dev / test questions cite."""
    cited = set(cited)
    t = threads.set_index("doc_id")
    out = set(cited)
    out |= set(threads.doc_id[threads.thread_id.isin(t.thread_id.reindex(list(cited)).dropna())])
    out |= set(threads.doc_id[threads.group_id.isin(t.group_id.reindex(list(cited)).dropna())])
    n = nbrs.set_index("doc_id").neighbour_ids
    for d in cited & set(n.index):
        out |= set(n.loc[d])
    # later messages that list a cited message as a neighbour are its copies or updates
    out |= {d for d, ns in zip(nbrs.doc_id, nbrs.neighbour_ids, strict=True) if cited.intersection(ns)}
    # last, every near copy of anything removed
    c = dup.set_index("doc_id").cluster_id
    out |= set(dup.doc_id[dup.cluster_id.isin(c.reindex(list(out)).dropna())])
    return out


def counts(table: pd.DataFrame, threads: pd.DataFrame, dup: pd.DataFrame, n_pairs: int,
           announcements: pd.DataFrame, n_forward_pairs: int = 0) -> dict:  # fmt: skip
    msg = threads.merge(table[["group_id", "unit_id", "flagged", "split"]], on="group_id")
    quote = msg[msg.link_rule == "quote"]
    ann = announcements.merge(table[["group_id", "split"]], left_on="new_group", right_on="group_id")
    out = {
        "near_duplicate_pairs": n_pairs,
        "near_duplicate_docs": int((dup["size"] > 1).sum()),
        "forward_copy_pairs": n_forward_pairs,
        "groups": int(len(table)),
        "units": int(table.unit_id.nunique()),
        "largest_unit_groups": int(table.groupby("unit_id").size().max()),
        "flagged_units": int(table[table.flagged].unit_id.nunique()),
    }
    for s in SPLITS:
        m = msg[msg.split == s]
        out[s] = {
            "units": int(table[table.split == s].unit_id.nunique()),
            "groups": int((table.split == s).sum()),
            "messages": int(len(m)),
            "message_share": round(len(m) / len(msg), 4),
            "flagged_messages": int(m.flagged.sum()),
            "announcements": int((ann.split == s).sum()),
            "quote_links": int((quote.split == s).sum()),
        }
    return out


def _write_gz(df: pd.DataFrame, path: Path) -> str:
    """Byte-stable gzip CSV (no timestamp in the header) and its sha256."""
    raw = df.to_csv(index=False, lineterminator="\n").encode()
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as f:
        f.write(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8", newline="\n"
    )
    return digest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--table", default="data/interim/clean.parquet")
    ap.add_argument("--threads", default="data/interim/threads.parquet")
    ap.add_argument("--neighbours", default="data/interim/neighbours.parquet")
    ap.add_argument("--changes", default="data/interim/change_candidates.parquet")
    ap.add_argument("--out", default="splits/enron_groups.csv.gz")
    ap.add_argument("--clusters", default="data/interim/near_dup_clusters.parquet")
    ap.add_argument("--counts", default="results/enron_stats/split_counts.json")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    cfg = config["split"]
    df = pd.read_parquet(args.table, columns=["doc_id", "body", "removed"])
    words = pd.Series(df.body.fillna("").str.split().str.len().to_numpy(), index=df.doc_id)
    threads = pd.read_parquet(args.threads)
    nbrs = pd.read_parquet(args.neighbours)
    ann = pd.read_parquet(args.changes, columns=["new_id", "new_group"])

    pairs = near_dup_pairs(nbrs, words)
    ch = config["chunking"]
    fwd = forwarded_texts(df, threads, ch["forwarded_min_words"]) if ch.get("forwarded") else {}
    fpairs = forward_pairs(fwd)
    dup = clusters(df.doc_id, pd.concat([pairs, fpairs], ignore_index=True))
    table = split_groups(threads, pairs, set(ann.new_group), cfg["strata"], config["seed"])
    digest = _write_gz(table[["group_id", "unit_id", "flagged", "split"]], Path(args.out))
    dup.to_parquet(args.clusters, index=False)
    out = counts(table, threads, dup, len(pairs), ann, len(fpairs)) | {
        "sha256": digest,
        "strata": cfg["strata"],
    }
    Path(args.counts).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
