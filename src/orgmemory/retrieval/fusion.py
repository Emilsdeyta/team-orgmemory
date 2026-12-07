"""B2: hybrid retrieval, BM25 and dense fused with reciprocal rank fusion (issue #5).

    rrf(d) = sum over the ranked lists that contain d of 1 / (k + rank(d)),  rank starting at 1

k = 60 (Cormack et al., 2009). RRF uses ranks only, so the BM25 and cosine scales never need to be
calibrated against each other. Both input lists are already limited to the readable set, so the
fused list is too.
"""

from __future__ import annotations

from collections.abc import Sequence

from orgmemory.schemas import Candidate, QueryPlan


def rrf_fuse(ranked_lists: Sequence[Sequence[Candidate]], k: int = 60) -> list[Candidate]:
    """Fuse ranked candidate lists into one, best first; ties broken by doc_id.

    A fused candidate keeps the chunk of the list that ranked it highest, every input score it had
    (`bm25`, `dense`, ...) and gets `rrf` as its last score.
    """
    fused: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    merged: dict[str, Candidate] = {}
    for ranked in ranked_lists:
        for rank, cand in enumerate(ranked, start=1):
            fused[cand.doc_id] = fused.get(cand.doc_id, 0.0) + 1.0 / (k + rank)
            if cand.doc_id not in merged:
                merged[cand.doc_id] = Candidate(
                    doc_id=cand.doc_id,
                    chunk_id=cand.chunk_id,
                    date=cand.date,
                    group_id=cand.group_id,
                    via=cand.via,
                    scores=dict(cand.scores),
                )
                best_rank[cand.doc_id] = rank
            else:
                target = merged[cand.doc_id]
                target.scores.update(cand.scores)
                if rank < best_rank[cand.doc_id]:
                    target.chunk_id = cand.chunk_id
                    best_rank[cand.doc_id] = rank
    for doc_id, cand in merged.items():
        cand.scores.pop("rrf", None)
        cand.scores["rrf"] = fused[doc_id]  # last key: Candidate.score reads the last stage's score
    return sorted(merged.values(), key=lambda c: (-c.scores["rrf"], c.doc_id))


class HybridRetriever:
    """Top `top_k_each` from every retriever, fused with RRF, cut to k."""

    def __init__(self, retrievers: Sequence, top_k_each: int = 100, rrf_k: int = 60) -> None:
        self.retrievers = list(retrievers)
        self.top_k_each = top_k_each
        self.rrf_k = rrf_k

    def retrieve(self, plan: QueryPlan, readable: frozenset[str], k: int) -> list[Candidate]:
        depth = max(self.top_k_each, k)
        lists = [r.retrieve(plan, readable, depth) for r in self.retrievers]
        return rrf_fuse(lists, k=self.rrf_k)[:k]
