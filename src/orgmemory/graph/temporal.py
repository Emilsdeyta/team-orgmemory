"""Temporal graph (#17), graph expansion (#17, #34) and the temporal resolver (#16).

Edges:
  * thread: messages of one reconstructed reply chain (#2);
  * supersedes: an announcement of a change and the earlier messages the change miner (#9) lists as
    its hints, weighted by their TF-IDF similarity. Hints are weak (DATA.md: the earlier version is
    among them in about one case in six, one in three at the top), so the expander follows only the
    top hint, and the resolver uses supersedes edges only at or above ``supersedes_min_cos`` (tuned
    on dev); without that threshold it keeps to the anchor's group (ARCHITECTURE §4, fallback).

Access (§4.1): the expander adds only messages in ``readable``; the resolver sees only what it is
given, so its timeline holds only readable versions.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from orgmemory.schemas import Candidate, QueryPlan, Resolution
from orgmemory.store import Store

_WORD = re.compile(r"[a-z0-9][a-z0-9'-]{2,}")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class TemporalGraph:
    def __init__(self, store: Store, supersedes: Iterable[tuple[str, str, float, int]] = ()) -> None:
        """``supersedes``: (new doc_id, earlier doc_id, similarity, hint rank from 0)."""
        self.store = store
        self.thread: dict[str, list[str]] = defaultdict(list)
        for m in sorted(store.messages.values(), key=lambda m: (m.date, m.doc_id)):
            self.thread[m.thread_id].append(m.doc_id)
        self.earlier: dict[str, list[tuple[str, float, int]]] = defaultdict(list)
        self.later: dict[str, list[tuple[str, float, int]]] = defaultdict(list)
        for new, old, sim, rank in supersedes:
            if new in store.messages and old in store.messages and new != old:
                self.earlier[new].append((old, sim, rank))
                self.later[old].append((new, sim, rank))
        self.chunks: dict[str, list] = defaultdict(list)
        for c in store.chunks:
            self.chunks[c.doc_id].append(c)

    @classmethod
    def from_config(cls, store: Store, cfg: dict) -> TemporalGraph:
        cached = getattr(store, "_temporal_graph", None)
        if cached is not None:
            return cached
        path = cfg.get("graph", {}).get("change_candidates")
        edges: list[tuple[str, str, float, int]] = []
        if path is not None:
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"graph.change_candidates {path!r} does not exist; run `make changes`"
                )
            import pandas as pd

            df = pd.read_parquet(path, columns=["new_id", "hint_ids", "hint_similarity"])
            for new, hints, sims in df.itertuples(index=False):
                edges += [(new, h, float(s), r) for r, (h, s) in enumerate(zip(hints, sims, strict=True))]
        graph = cls(store, edges)
        store._temporal_graph = graph  # built once per store, shared by expander and resolver
        return graph

    def supersedes_edges(self, doc_id: str, min_sim: float | None, max_rank: int | None = None) -> list[str]:
        """Neighbours by supersedes edges in both directions, at or above min_sim (None: none)."""
        if min_sim is None:
            return []
        return [
            d
            for d, s, r in self.earlier[doc_id] + self.later[doc_id]
            if s >= min_sim and (max_rank is None or r < max_rank)
        ]

    def best_chunk(self, doc_id: str, query: set[str]):
        chunks = self.chunks.get(doc_id)
        if not chunks:
            return None
        return max(chunks, key=lambda c: (len(query & _words(c.text)), -chunks.index(c)))


class GraphExpander:
    """From the top candidates: thread neighbours and the top supersedes hint in both directions.

    At most ``max_added`` readable messages are added, those sharing most words with the query.
    """

    def __init__(self, graph: TemporalGraph, from_top: int = 10, max_added: int = 30) -> None:
        self.graph, self.from_top, self.max_added = graph, from_top, max_added

    def expand(
        self, plan: QueryPlan, candidates: list[Candidate], readable: frozenset[str]
    ) -> list[Candidate]:
        g, have = self.graph, {c.doc_id for c in candidates}
        query = _words(plan.text)
        found: dict[str, str] = {}
        for c in candidates[: self.from_top]:
            m = g.store.messages.get(c.doc_id)
            if m is None:
                continue
            for d in g.thread[m.thread_id]:
                found.setdefault(d, "graph:thread")
            for d in g.supersedes_edges(c.doc_id, min_sim=0.0, max_rank=1):
                found.setdefault(d, "graph:supersedes")
        new = [(d, via) for d, via in found.items() if d not in have and d in readable]
        scored = []
        for d, via in new:
            chunk = g.best_chunk(d, query)
            if chunk is not None:
                scored.append((len(query & _words(chunk.text)), d, via, chunk))
        scored.sort(key=lambda t: (-t[0], t[1]))
        added = [
            Candidate(
                doc_id=d,
                chunk_id=ch.chunk_id,
                date=g.store.messages[d].date,
                group_id=g.store.messages[d].group_id,
                via=via,
            )  # fmt: skip
            for _, d, via, ch in scored[: self.max_added]
        ]
        return list(candidates) + added


class TemporalResolver:
    """ARCHITECTURE §4: the latest relevant version on or before the window end, and the latest overall."""

    def __init__(
        self, graph: TemporalGraph | None, min_rel: float | None = None, min_sup: float | None = None
    ):
        self.graph, self.min_rel, self.min_sup = graph, min_rel, min_sup

    def _component(self, start: str, members: set[str]) -> set[str]:
        """Candidates connected to start by supersedes edges at or above min_sup."""
        if self.graph is None or self.min_sup is None:
            return {start}
        seen, todo = {start}, [start]
        while todo:
            for d in self.graph.supersedes_edges(todo.pop(), self.min_sup):
                if d in members and d not in seen:
                    seen.add(d)
                    todo.append(d)
        return seen

    def _path(self, new: str, old: str) -> bool:
        """A chain of supersedes edges from new back to old (new -> earlier -> ...)."""
        seen, todo = {new}, [new]
        while todo:
            for d, s, _ in self.graph.earlier[todo.pop()]:
                if s >= self.min_sup and d not in seen:
                    if d == old:
                        return True
                    seen.add(d)
                    todo.append(d)
        return False

    def resolve(self, plan: QueryPlan, ranked: list[Candidate]) -> Resolution:
        rel = [c for c in ranked if self.min_rel is None or c.score >= self.min_rel]
        if not rel:
            return Resolution(as_of=None, current=None, changed=False, timeline=[])
        anchor = rel[0]
        linked = self._component(anchor.doc_id, {c.doc_id for c in rel})
        chain, seen = [], set()
        for c in rel:  # best-scored chunk per message
            if c.doc_id not in seen and (c.group_id == anchor.group_id or c.doc_id in linked):
                seen.add(c.doc_id)
                chain.append(c)

        def latest(cs: list[Candidate]) -> Candidate | None:
            return max(cs, key=lambda c: (c.date, c.score), default=None)

        as_of = latest([c for c in chain if c.date <= plan.window.end])
        current = latest(chain)
        changed = as_of is not None and current is not None and current.doc_id != as_of.doc_id
        if changed and self.graph is not None and self.min_sup is not None:
            changed = self._path(current.doc_id, as_of.doc_id)
        timeline = sorted(chain, key=lambda c: (c.date, c.doc_id))
        return Resolution(as_of=as_of, current=current, changed=changed, timeline=timeline)
