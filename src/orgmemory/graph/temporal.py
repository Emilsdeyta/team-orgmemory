"""Temporal graph (#17), graph expansion (#17, #34) and the temporal resolver (#16).

Edges:
  * thread: messages of one reconstructed reply chain (#2);
  * supersedes: an announcement of a change and the earlier messages the change miner (#9) lists as
    its hints, weighted by their TF-IDF similarity. Hints are weak (DATA.md: the earlier version is
    among them in about one case in six, one in three at the top), so the expander follows only the
    top hint, and the resolver uses supersedes edges only at or above ``supersedes_min_cos`` (tuned
    on dev); without that threshold it keeps to the anchor's group (ARCHITECTURE §4, fallback).

Which candidates form the chain (tuned on dev, DATA.md "Resolver"): a message joins when it is linked
to the anchor (same group, same thread, a supersedes hint, or a subject that matches once "RE:",
"FW:", "Updated", ... are stripped) and its own text, not the header or quoted text, shares at
least ``own_text_ratio`` of the anchor's question words. That keeps out "Thanks!" replies and
forwards whose subject matches but whose text says nothing new.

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
_STOP = frozenset(
    "the and for are was were what when where which who whom how why did does this that with from has have"
    " had been will would should could about into after before over than then them they their there these"
    " those our your you his her she him not but any all can may per via its it's".split()
)
_SUBJECT_PREFIX = re.compile(
    r"^\s*((re|fw|fwd|updated?|revised|reminder|changes?|cancell?ed|postponed|amendment)\s*[:\-!]*\s*)+",
    re.I,
)


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _content_words(text: str) -> set[str]:
    return _words(text) - _STOP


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
        self._own: dict[str, set[str]] = {}

    def own_words(self, doc_id: str) -> set[str]:
        """Content words of the message's own text: no header line, no forwarded-text chunks (":f")."""
        if doc_id not in self._own:
            parts = [c.text.split("\n", 1)[-1] for c in self.chunks.get(doc_id, ()) if ":f" not in c.chunk_id]
            self._own[doc_id] = _content_words(" ".join(parts))
        return self._own[doc_id]

    def subject_words(self, doc_id: str) -> set[str]:
        return _content_words(_SUBJECT_PREFIX.sub("", self.store.messages[doc_id].subject or ""))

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
    """ARCHITECTURE §4: the latest relevant version on or before the window end, and the latest overall.

    With the defaults the chain is the anchor (top candidate) and its group, plus supersedes neighbours
    at or above ``min_sup``. The tuned config adds: the anchor is the best own-text match among the
    first ``anchor_from`` candidates, only the first ``pool`` candidates are considered, thread and
    subject links (Jaccard >= ``subject_link``) count, and ``own_text_ratio`` filters the chain.
    """

    def __init__(
        self,
        graph: TemporalGraph | None,
        min_rel: float | None = None,
        min_sup: float | None = None,
        *,
        own_text_ratio: float | None = None,
        pool: int | None = None,
        anchor_from: int = 1,
        subject_link: float | None = None,
    ):
        self.graph, self.min_rel, self.min_sup = graph, min_rel, min_sup
        self.own_text_ratio, self.pool, self.anchor_from = own_text_ratio, pool, max(1, anchor_from)
        self.subject_link = subject_link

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

    def _linked(self, c: Candidate, anchor: Candidate, linked: set[str]) -> bool:
        if c.group_id == anchor.group_id or c.doc_id in linked:
            return True
        if self.graph is None or self.own_text_ratio is None:
            return False
        msgs = self.graph.store.messages
        if msgs[c.doc_id].thread_id == msgs[anchor.doc_id].thread_id:
            return True
        hints = self.graph.earlier[anchor.doc_id] + self.graph.later[anchor.doc_id]
        if any(d == c.doc_id for d, _, _ in hints):
            return True
        if self.subject_link is not None:
            a, b = self.graph.subject_words(anchor.doc_id), self.graph.subject_words(c.doc_id)
            return bool(a) and len(a & b) / len(a | b) >= self.subject_link
        return False

    def resolve(self, plan: QueryPlan, ranked: list[Candidate]) -> Resolution:
        rel = [c for c in ranked if self.min_rel is None or c.score >= self.min_rel]
        if self.pool is not None:
            rel = rel[: self.pool]
        if not rel:
            return Resolution(as_of=None, current=None, changed=False, timeline=[])

        own = None
        if self.graph is not None and self.own_text_ratio is not None:
            query = _content_words(plan.text)

            def own(c: Candidate) -> int:
                return len(query & self.graph.own_words(c.doc_id))

        head = rel[: self.anchor_from]
        anchor = head[0] if own is None else max(head, key=lambda c: (own(c), -head.index(c)))
        floor = 0.0 if own is None else max(1.0, self.own_text_ratio * own(anchor))
        linked = self._component(anchor.doc_id, {c.doc_id for c in rel})
        chain, seen = [], set()
        for c in rel:  # best-scored chunk per message
            if c.doc_id in seen or not self._linked(c, anchor, linked):
                continue
            if own is not None and c.doc_id != anchor.doc_id and own(c) < floor:
                continue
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
