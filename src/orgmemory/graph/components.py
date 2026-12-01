"""Expander and resolver implementations. Owner: Memory and answers (role C).

Register new ones with @register("expander", name) / @register("resolver", name). An expander may add
only messages in `readable`: a supersedes edge can point into another department's private mail.
"""

from __future__ import annotations

from orgmemory.registry import register
from orgmemory.schemas import Candidate, QueryPlan, Resolution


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
