"""Retriever and reranker implementations. Owner: Retrieval (role B).

Register new ones with @register("retriever", name) / @register("reranker", name). A retriever must
score only messages in `readable` (filter before ranking, never after); tests/test_contracts.py checks
every registered implementation automatically.
"""

from __future__ import annotations

import math
import re

from orgmemory.registry import register
from orgmemory.schemas import Candidate, QueryPlan
from orgmemory.store import Store

_TOKEN = re.compile(r"[a-z0-9$]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it of on or that the this to was what when "
    "which who will with did does do".split()
)


def tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOP}


class TokenOverlapRetriever:
    """Starting point: word overlap, length-normalised. Superseded by B0–B2 (bm25s, dense, hybrid)."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self._chunk_tokens = [(c, tokens(c.text)) for c in store.chunks]

    def retrieve(self, plan: QueryPlan, readable: frozenset[str], k: int) -> list[Candidate]:
        query = tokens(plan.text)
        best: dict[str, tuple[float, str]] = {}
        for chunk, toks in self._chunk_tokens:
            if chunk.doc_id not in readable or not toks:
                continue
            score = len(query & toks) / math.sqrt(len(toks))
            if score > 0 and score > best.get(chunk.doc_id, (0.0, ""))[0]:
                best[chunk.doc_id] = (score, chunk.chunk_id)
        top = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[:k]
        return [
            Candidate(
                doc_id=d,
                chunk_id=cid,
                date=self.store.messages[d].date,
                group_id=self.store.messages[d].group_id,
                scores={"overlap": s},
            )
            for d, (s, cid) in top
        ]


class NoReranker:
    """Keeps the retrieval order: the rows without M2 (`m2_text` / `m2_time` are in retrieval/rerank.py)."""

    def rerank(self, plan: QueryPlan, candidates: list[Candidate]) -> list[Candidate]:
        return sorted(candidates, key=lambda c: -c.score)


@register("retriever", "token_overlap")
def make_token_overlap(store, cfg):
    return TokenOverlapRetriever(store)


# ----------------------------------------------------------------- B0–B2 baselines (issue #5)
# The modules are imported inside the factories so that `bm25s` and the dense encoder are only
# loaded when a config actually selects them.


def _bm25(store, cfg, index=None):
    from orgmemory.retrieval.bm25 import Bm25Retriever

    r = cfg.get("retrieval", {})
    return Bm25Retriever(store, k1=r.get("bm25_k1", 1.5), b=r.get("bm25_b", 0.75), index=index)


def _dense(store, cfg, index=None):
    from orgmemory.retrieval.dense import DenseRetriever, make_encoder

    r = cfg.get("retrieval", {})
    encoder = make_encoder(r.get("dense", "BAAI/bge-base-en-v1.5"), batch_size=r.get("dense_batch_size", 64))
    return DenseRetriever(store, encoder, cache_dir=r.get("dense_cache"), index=index)


@register("retriever", "bm25s")
def make_bm25s(store, cfg):
    return _bm25(store, cfg)


@register("retriever", "dense")
def make_dense(store, cfg):
    return _dense(store, cfg)


@register("retriever", "hybrid")
def make_hybrid(store, cfg):
    from orgmemory.retrieval.chunk_index import ChunkIndex
    from orgmemory.retrieval.fusion import HybridRetriever

    r = cfg.get("retrieval", {})
    index = ChunkIndex(store)  # shared, so the readable mask is built once per asker
    return HybridRetriever(
        [_bm25(store, cfg, index), _dense(store, cfg, index)],
        top_k_each=r.get("top_k_each", 100),
        rrf_k=r.get("rrf_k", 60),
    )


@register("reranker", "none")
def make_no_reranker(store, cfg):
    return NoReranker()


@register("reranker", "m2_text")
def make_m2_text(store, cfg):
    from orgmemory.retrieval.rerank import make_m2

    return make_m2(store, cfg, "m2_text")


@register("reranker", "m2_time")
def make_m2_time(store, cfg):
    from orgmemory.retrieval.rerank import make_m2

    return make_m2(store, cfg, "m2_time")
