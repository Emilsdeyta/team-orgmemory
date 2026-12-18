"""Expander and resolver implementations. Owner: Memory and answers (role C).

Register new ones with @register("expander", name) / @register("resolver", name). An expander may add
only messages in `readable`: a supersedes edge can point into another department's private mail.
"""

from __future__ import annotations

from orgmemory.registry import register
from orgmemory.schemas import Candidate, QueryPlan, Resolution
from orgmemory.utils.config import threshold


class NoExpander:
    """Adds nothing. The thread/supersedes expansion replaces it (issue #17)."""

    def expand(
        self, plan: QueryPlan, candidates: list[Candidate], readable: frozenset[str]
    ) -> list[Candidate]:
        return list(candidates)


class TopOneResolver:
    """Takes the best candidate as both the as-of and the current version. The rule in
    docs/ARCHITECTURE.md §4 replaces it (issue #16)."""

    def resolve(self, plan: QueryPlan, ranked: list[Candidate]) -> Resolution:
        top = ranked[0]
        return Resolution(as_of=top, current=top, changed=False, timeline=[top])


@register("expander", "none")
def make_no_expander(store, cfg):
    return NoExpander()


@register("resolver", "top1")
def make_top_one(store, cfg):
    return TopOneResolver()


@register("expander", "graph")
def make_graph_expander(store, cfg):
    from orgmemory.graph.temporal import GraphExpander, TemporalGraph

    g = cfg.get("graph", {})
    return GraphExpander(
        TemporalGraph.from_config(store, cfg), g.get("expand_from_top", 10), g.get("max_added", 30)
    )


@register("resolver", "temporal")
def make_temporal_resolver(store, cfg):
    from orgmemory.graph.temporal import TemporalGraph, TemporalResolver

    r = cfg.get("resolver", {})
    return TemporalResolver(
        TemporalGraph.from_config(store, cfg),
        threshold(r.get("min_rel_score")),
        threshold(cfg.get("graph", {}).get("supersedes_min_cos")),
        own_text_ratio=r.get("own_text_ratio"),
        pool=r.get("pool"),
        anchor_from=r.get("anchor_from", 1),
        subject_link=r.get("subject_link"),
    )
