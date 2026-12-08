"""Chunk bookkeeping shared by the BM25 and dense retrievers (issue #5).

Both retrievers score chunks and return messages. This module holds the two steps they share:

  * the readable mask: a boolean array over chunks, so a retriever ranks only what the asker may
    read (filter before ranking, docs/ARCHITECTURE.md §4.1);
  * the roll-up: a message's score is the best score of its chunks (`chunking.eval_unit: message`).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from orgmemory.schemas import Candidate
from orgmemory.store import Store

_MASK_CACHE_SIZE = 16


class ChunkIndex:
    """Positions of the store's chunks and the message each one belongs to."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.chunk_ids: list[str] = [c.chunk_id for c in store.chunks]
        self.texts: list[str] = [c.text for c in store.chunks]
        self.doc_ids: list[str] = sorted({c.doc_id for c in store.chunks})
        doc_pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.chunk_doc = np.fromiter((doc_pos[c.doc_id] for c in store.chunks), dtype=np.int64)
        self._masks: OrderedDict[frozenset[str], np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def readable_mask(self, readable: frozenset[str]) -> np.ndarray:
        """True for every chunk whose message is in `readable`. Cached per readable set."""
        mask = self._masks.get(readable)
        if mask is None:
            doc_ok = np.fromiter((d in readable for d in self.doc_ids), dtype=bool, count=len(self.doc_ids))
            mask = doc_ok[self.chunk_doc]
            self._masks[readable] = mask
            if len(self._masks) > _MASK_CACHE_SIZE:
                self._masks.popitem(last=False)
        else:
            self._masks.move_to_end(readable)
        return mask

    def top_messages(
        self,
        chunk_scores: np.ndarray,
        readable: frozenset[str],
        k: int,
        score_name: str,
        min_score: float | None = None,
    ) -> list[Candidate]:
        """The k best readable messages, each scored by its best chunk, best first.

        Unreadable chunks are set to -inf before any ranking happens, so they can never take a place
        in the top k. Ties are broken by doc_id so that runs are reproducible.
        """
        if k <= 0 or len(chunk_scores) == 0:
            return []
        scores = np.where(self.readable_mask(readable), chunk_scores.astype(np.float64), -np.inf)
        if min_score is not None:
            scores = np.where(scores > min_score, scores, -np.inf)

        doc_best = np.full(len(self.doc_ids), -np.inf)
        np.maximum.at(doc_best, self.chunk_doc, scores)
        valid = np.flatnonzero(np.isfinite(doc_best))
        if len(valid) == 0:
            return []
        # Sort by score descending, then doc_id ascending (doc_ids is sorted, so position = doc_id order).
        order = valid[np.lexsort((valid, -doc_best[valid]))][:k]

        # Best chunk of each chosen message: the first chunk that reaches the message's best score.
        chosen = {int(d): None for d in order}
        for pos in np.flatnonzero(np.isin(self.chunk_doc, order)):
            d = int(self.chunk_doc[pos])
            if chosen[d] is None and scores[pos] == doc_best[d]:
                chosen[d] = int(pos)

        out = []
        for d in order:
            doc_id = self.doc_ids[int(d)]
            message = self.store.messages[doc_id]
            out.append(
                Candidate(
                    doc_id=doc_id,
                    chunk_id=self.chunk_ids[chosen[int(d)]],
                    date=message.date,
                    group_id=message.group_id,
                    scores={score_name: float(doc_best[int(d)])},
                )
            )
        return out
