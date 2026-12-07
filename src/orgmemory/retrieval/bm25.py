"""B0: BM25 over chunks with `bm25s` (issue #5).

`bm25s` keeps the index as a sparse matrix, so scoring a query is a few vector operations. We take
the score of every chunk, mask out what the asker may not read, and only then rank
(docs/ARCHITECTURE.md §4.1). `rank_bm25` is not used: it loops over every document in Python.
"""

from __future__ import annotations

import bm25s
import numpy as np

from orgmemory.retrieval.chunk_index import ChunkIndex
from orgmemory.schemas import Candidate, QueryPlan
from orgmemory.store import Store

STOPWORDS = "en"


def _tokenize(texts: list[str]) -> list[list[str]]:
    return bm25s.tokenize(texts, stopwords=STOPWORDS, return_ids=False, show_progress=False)


class Bm25Retriever:
    """Okapi BM25 (k1, b) over the store's chunks; message score = best chunk score."""

    name = "bm25"

    def __init__(self, store: Store, k1: float = 1.5, b: float = 0.75, index: ChunkIndex | None = None):
        self.index = index or ChunkIndex(store)
        self.model = bm25s.BM25(k1=k1, b=b)
        if len(self.index):
            self.model.index(_tokenize(self.index.texts), show_progress=False)
        self._vocab = set(self.model.vocab_dict) if len(self.index) else set()

    def chunk_scores(self, text: str) -> np.ndarray:
        """BM25 score of every chunk for `text`; zeros when no query word is in the vocabulary."""
        terms = [t for t in _tokenize([text])[0] if t in self._vocab]
        if not terms:
            return np.zeros(len(self.index), dtype=np.float32)
        return np.asarray(self.model.get_scores(terms), dtype=np.float32)

    def retrieve(self, plan: QueryPlan, readable: frozenset[str], k: int) -> list[Candidate]:
        # min_score=0: a message that shares no word with the question is not a BM25 match.
        return self.index.top_messages(self.chunk_scores(plan.text), readable, k, self.name, min_score=0.0)
