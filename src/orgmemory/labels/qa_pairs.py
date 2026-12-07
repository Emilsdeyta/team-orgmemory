"""L1 question->reply training pairs from train/val groups (issue #11, ARCHITECTURE §3.5).

Rules:
  * Exact parent only (``link_rule == "quote"`` from #2 threads).
  * Query = question sentence(s) from the parent's own (quote-stripped) text + parent subject.
    (Optional fallback ``include_requests=True`` adds request sentences if L1 + L2 < 10,000.)
  * Positive = quote-stripped reply with >= 10 tokens whose sender was among the parent's recipients.
  * Negatives = up to 50 BM25/lexical hard negatives strictly from OTHER groups, OUTSIDE content
    neighbours and near-duplicate clusters, and NEVER from guarded or val/test messages.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from orgmemory.ingest.enron import normalize_subject
from orgmemory.retrieval.components import tokens

MIN_REPLY_TOKENS = 10
DEFAULT_MAX_NEGATIVES = 50

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_REQUEST_CUE = re.compile(
    r"\b(?:please\s+(?:send|let\s+me\s+know|advise|confirm|forward|provide|review|check)"
    r"|could\s+you|would\s+you|can\s+you|let\s+me\s+know\s+(?:if|when|whether))\b",
    re.I,
)


@dataclass(frozen=True)
class L1Pair:
    label_id: str
    split: str
    query: str
    query_doc_id: str
    query_date: str
    query_group_id: str
    query_thread_id: str
    pos_doc_id: str
    pos_date: str
    pos_group_id: str
    pos_text: str
    neg_doc_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "split": self.split,
            "query": self.query,
            "query_doc_id": self.query_doc_id,
            "query_date": self.query_date,
            "query_group_id": self.query_group_id,
            "query_thread_id": self.query_thread_id,
            "pos_doc_id": self.pos_doc_id,
            "pos_date": self.pos_date,
            "pos_group_id": self.pos_group_id,
            "pos_text": self.pos_text,
            "neg_doc_ids": list(self.neg_doc_ids),
        }


def extract_question_sentences(body: str, *, include_requests: bool = False) -> list[str]:
    """Extract genuine question sentences (ending in '?'), plus optional request sentences."""
    out: list[str] = []
    for raw in _SENTENCE_SPLIT.split(body or ""):
        sent = " ".join(raw.split()).strip()
        if len(sent) < 8:
            continue
        if sent.endswith("?"):
            out.append(sent)
        elif include_requests and _REQUEST_CUE.search(sent):
            out.append(sent)
    return out


def _seq(val: Any) -> tuple[Any, ...]:
    if val is None:
        return ()
    return tuple(val)


def _iso(val: Any) -> str:
    return val.isoformat() if hasattr(val, "isoformat") else str(val)


def load_precomputed_negatives(path: str | Path) -> dict[str, tuple[str, ...]]:
    """Load #5 BM25 negatives from JSONL or Parquet keyed by ``query_doc_id`` / ``doc_id``."""
    p = Path(path)
    out: dict[str, tuple[str, ...]] = {}
    if p.suffix == ".parquet":
        df = pd.read_parquet(p)
        id_col = "query_doc_id" if "query_doc_id" in df.columns else "doc_id"
        neg_col = "neg_doc_ids" if "neg_doc_ids" in df.columns else "negatives"
        for qid, negs in zip(df[id_col], df[neg_col], strict=True):
            out[str(qid)] = tuple(str(x) for x in _seq(negs))
        return out

    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            qid = str(obj.get("query_doc_id") or obj.get("doc_id") or obj.get("qid"))
            negs = obj.get("neg_doc_ids") or obj.get("negatives") or []
            out[qid] = tuple(str(x) for x in negs)
    return out


def _build_neighbour_lookup(neighbours_df: pd.DataFrame | None) -> dict[str, set[str]]:
    if neighbours_df is None or neighbours_df.empty:
        return {}
    out: dict[str, set[str]] = defaultdict(set)
    for did, nids in zip(neighbours_df["doc_id"], neighbours_df["neighbour_ids"], strict=True):
        d = str(did)
        for nid in _seq(nids):
            n = str(nid)
            out[d].add(n)
            out[n].add(d)
    return out


def _build_cluster_lookup(dup_df: pd.DataFrame | None) -> dict[str, set[str]]:
    if dup_df is None or dup_df.empty:
        return {}
    by_cluster: dict[str, set[str]] = defaultdict(set)
    for did, cid in zip(dup_df["doc_id"], dup_df["cluster_id"], strict=True):
        by_cluster[str(cid)].add(str(did))
    out: dict[str, set[str]] = {}
    for members in by_cluster.values():
        if len(members) > 1:
            for d in members:
                out[d] = members
    return out


def _lexical_negatives(
    query: str,
    *,
    allowed_docs: Sequence[str],
    inverted: Mapping[str, set[str]],
    doc_tokens: Mapping[str, set[str]],
    doc_groups: Mapping[str, str],
    forbidden_groups: set[str],
    forbidden_docs: set[str],
    k: int,
) -> tuple[str, ...]:
    q_toks = tokens(query)
    if not q_toks:
        return ()
    scores: Counter[str] = Counter()
    for t in q_toks:
        for did in inverted.get(t, ()):
            if did in forbidden_docs or doc_groups.get(did) in forbidden_groups:
                continue
            scores[did] += 1
    if not scores:
        # Deterministic fallback from allowed pool outside forbidden groups/docs
        fallback = [
            d for d in allowed_docs if d not in forbidden_docs and doc_groups.get(d) not in forbidden_groups
        ]
        return tuple(fallback[:k])
    ranked = sorted(
        scores.items(),
        key=lambda kv: (-kv[1] / (len(doc_tokens[kv[0]]) ** 0.5 or 1.0), kv[0]),
    )
    return tuple(d for d, _ in ranked[:k])


def build_l1_pairs(
    clean_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    *,
    guarded_doc_ids: Iterable[str] = (),
    neighbours_df: pd.DataFrame | None = None,
    dup_df: pd.DataFrame | None = None,
    bm25_negatives: Mapping[str, Sequence[str]] | None = None,
    splits: tuple[str, ...] = ("train",),
    include_requests: bool = False,
    max_negatives: int = DEFAULT_MAX_NEGATIVES,
) -> list[L1Pair]:
    """Build L1 question->reply pairs strictly on ``splits`` avoiding ``guarded_doc_ids``."""
    guarded = set(guarded_doc_ids)
    allowed_splits = set(splits)

    thr = threads_df.set_index("doc_id")
    msg_map = clean_df.set_index("doc_id").to_dict("index")
    nbr_map = _build_neighbour_lookup(neighbours_df)
    dup_map = _build_cluster_lookup(dup_df)

    # Pre-index eligible negative pool per split (never val/test for train, never guarded)
    pool_by_split: dict[str, list[str]] = defaultdict(list)
    doc_groups: dict[str, str] = {}
    doc_tokens: dict[str, set[str]] = {}
    inverted_by_split: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for did, trow in thr.iterrows():
        d = str(did)
        gid = str(trow["group_id"])
        sp = group_splits.get(gid)
        doc_groups[d] = gid
        if sp not in allowed_splits or d in guarded or d not in msg_map:
            continue
        m = msg_map[d]
        pool_by_split[sp].append(d)
        toks = tokens(f"{m.get('subject', '')} {m.get('body', '')}")
        doc_tokens[d] = toks
        for t in toks:
            inverted_by_split[sp][t].add(d)
    for sp in pool_by_split:
        pool_by_split[sp].sort()

    pairs: list[L1Pair] = []
    # Iterate quote-linked replies deterministically
    quote_rows = threads_df[threads_df["link_rule"] == "quote"].sort_values("doc_id")
    for row in quote_rows.to_dict("records"):
        reply_id = str(row["doc_id"])
        parent_id = str(row["parent_id"]) if row.get("parent_id") is not None else ""
        if not parent_id or reply_id in guarded or parent_id in guarded:
            continue
        if reply_id not in msg_map or parent_id not in msg_map or parent_id not in thr.index:
            continue

        reply_group = str(row["group_id"])
        parent_group = str(thr.loc[parent_id, "group_id"])
        reply_split = group_splits.get(reply_group)
        parent_split = group_splits.get(parent_group)
        if reply_split not in allowed_splits or parent_split != reply_split:
            continue

        parent = msg_map[parent_id]
        reply = msg_map[reply_id]

        reply_body = str(reply.get("body") or "").strip()
        if len(reply_body.split()) < MIN_REPLY_TOKENS:
            continue

        parent_rcpts = {
            str(a).strip().lower() for a in (*_seq(parent.get("to")), *_seq(parent.get("cc"))) if a
        }
        reply_sender = str(reply.get("sender") or "").strip().lower()
        if reply_sender not in parent_rcpts:
            continue

        q_sents = extract_question_sentences(
            str(parent.get("body") or ""), include_requests=include_requests
        )
        if not q_sents:
            continue

        subj = normalize_subject(str(parent.get("subject") or ""))
        query_text = f"{subj}: {' '.join(q_sents)}" if subj else " ".join(q_sents)

        forbidden_groups = {parent_group, reply_group}
        forbidden_docs = (
            {parent_id, reply_id}
            | nbr_map.get(parent_id, set())
            | nbr_map.get(reply_id, set())
            | dup_map.get(parent_id, set())
            | dup_map.get(reply_id, set())
            | guarded
        )

        # Filter precomputed #5 negatives if supplied; fill remaining slots lexically if needed
        chosen_negs: list[str] = []
        seen_negs: set[str] = set()
        if bm25_negatives:
            for cand in bm25_negatives.get(parent_id, ()):
                c = str(cand)
                if (
                    c in seen_negs
                    or c in forbidden_docs
                    or doc_groups.get(c) in forbidden_groups
                    or group_splits.get(doc_groups.get(c, "")) != reply_split
                ):
                    continue
                chosen_negs.append(c)
                seen_negs.add(c)
                if len(chosen_negs) >= max_negatives:
                    break

        if len(chosen_negs) < max_negatives:
            extra = _lexical_negatives(
                query_text,
                allowed_docs=pool_by_split[reply_split],
                inverted=inverted_by_split[reply_split],
                doc_tokens=doc_tokens,
                doc_groups=doc_groups,
                forbidden_groups=forbidden_groups,
                forbidden_docs=forbidden_docs | seen_negs,
                k=max_negatives - len(chosen_negs),
            )
            chosen_negs.extend(extra)

        pairs.append(
            L1Pair(
                label_id=f"L1-{len(pairs) + 1:06d}",
                split=reply_split,
                query=query_text,
                query_doc_id=parent_id,
                query_date=_iso(parent["date"]),
                query_group_id=parent_group,
                query_thread_id=str(thr.loc[parent_id, "thread_id"]),
                pos_doc_id=reply_id,
                pos_date=_iso(reply["date"]),
                pos_group_id=reply_group,
                pos_text=reply_body,
                neg_doc_ids=tuple(chosen_negs),
            )
        )
    return pairs


def export_l1_handcheck(pairs: Sequence[L1Pair], path: str | Path, *, n: int = 200, seed: int = 42) -> None:
    """Write ``n`` sampled L1 pairs as a Markdown hand-check sheet (A-data-evaluation §5.4)."""
    import random

    rng = random.Random(seed)
    sample = list(pairs) if len(pairs) <= n else rng.sample(list(pairs), n)
    lines = [
        f"# L1 question->reply hand check ({len(sample)} pairs, seed {seed})",
        "",
        "Tick whether the reply genuinely answers the extracted question without leaked quotes.",
        "",
    ]
    for i, p in enumerate(sample, 1):
        lines += [
            f"## {i}. `{p.label_id}` ({p.query_doc_id} -> {p.pos_doc_id})",
            f"- **Query:** {p.query}",
            "- **Reply:**",
            "```text",
            p.pos_text[:1000],
            "```",
            "- [ ] yes  - [ ] no  - [ ] can't tell",
            "",
        ]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
