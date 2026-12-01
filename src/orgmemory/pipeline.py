"""The question-answering pipeline: one object, used by both the API and the evaluation harness.

    plan → readable set → retrieve → expand → rerank → (abstain) → resolve → answer

Each stage is an interface below; implementations live in each module's `components.py` and are
chosen by name in the config (`pipeline:` block). After every stage the pipeline checks that nothing
outside the asker's readable set got through (docs/ARCHITECTURE.md §4.1).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from orgmemory import access, registry
from orgmemory.access import AccessIndex
from orgmemory.schemas import Answer, Candidate, Principal, QueryPlan, Resolution
from orgmemory.store import Store


class Planner(Protocol):
    def plan(self, text: str) -> QueryPlan: ...


class Retriever(Protocol):
    def retrieve(self, plan: QueryPlan, readable: frozenset[str], k: int) -> list[Candidate]:
        """At most k candidates, best first, all from `readable`."""
        ...


class Expander(Protocol):
    def expand(
        self, plan: QueryPlan, candidates: list[Candidate], readable: frozenset[str]
    ) -> list[Candidate]:
        """The candidates plus related versions; new ones only from `readable`."""
        ...


class Reranker(Protocol):
    def rerank(self, plan: QueryPlan, candidates: list[Candidate]) -> list[Candidate]:
        """The same candidates, rescored and sorted best first."""
        ...


class Resolver(Protocol):
    def resolve(self, plan: QueryPlan, ranked: list[Candidate]) -> Resolution: ...


class Answerer(Protocol):
    def answer(self, plan: QueryPlan, resolution: Resolution, ranked: list[Candidate]) -> Answer: ...


AuditSink = Callable[[dict], None]


def not_found(scope: str = "all") -> Answer:
    """The single "nothing to say" answer: identical whether nothing matched or nothing was readable."""
    return Answer(found=False, sentences=[], resolution=None, scope=scope)


@dataclass
class Pipeline:
    store: Store
    access_index: AccessIndex
    planner: Planner
    retriever: Retriever
    expander: Expander
    reranker: Reranker
    resolver: Resolver
    answerer: Answerer
    candidates: int = 50
    abstain_min_score: float | None = None
    audit: AuditSink | None = None
    names: dict[str, str] = field(default_factory=dict)

    def ask(self, text: str, principal: Principal) -> Answer:
        timings: dict[str, float] = {}

        def timed(stage: str, fn, *args):
            t0 = time.perf_counter()
            out = fn(*args)
            timings[stage] = round((time.perf_counter() - t0) * 1000, 2)
            return out

        scope = "all" if principal.role == "executive" else "accessible"
        readable = self.access_index.readable(principal)
        plan = timed("plan", self.planner.plan, text)
        found = timed("retrieve", self.retriever.retrieve, plan, readable, self.candidates)
        access.check("retriever", (c.doc_id for c in found), readable)
        found = timed("expand", self.expander.expand, plan, found, readable)
        access.check("expander", (c.doc_id for c in found), readable)
        ranked = timed("rerank", self.reranker.rerank, plan, found)
        access.check("reranker", (c.doc_id for c in ranked), readable)

        if not ranked or (self.abstain_min_score is not None and ranked[0].score < self.abstain_min_score):
            answer = not_found(scope)
        else:
            resolution = timed("resolve", self.resolver.resolve, plan, ranked)
            answer = timed("answer", self.answerer.answer, plan, resolution, ranked)
            answer.scope = scope
            access.check("answerer", (d for _, ids in answer.sentences for d in ids), readable)

        answer.timings_ms = timings
        if self.audit is not None:
            self.audit(
                {
                    "user": principal.user_id,
                    "role": principal.role,
                    "found": answer.found,
                    "cited": sorted({d for _, ids in answer.sentences for d in ids}),
                    "ms": round(sum(timings.values()), 2),
                }
            )
        return answer


def build_pipeline(cfg: dict, store: Store | None = None, audit: AuditSink | None = None) -> Pipeline:
    """Build the pipeline the config describes; `store` defaults to `corpus.messages`."""
    if store is None:
        store = Store.from_jsonl(cfg["corpus"]["messages"])
    stages = cfg["pipeline"]
    parts = {stage: registry.create(stage, stages[stage], store, cfg) for stage in registry.STAGES}
    return Pipeline(
        store=store,
        access_index=AccessIndex(store.messages.values()),
        candidates=stages.get("candidates", 50),
        abstain_min_score=cfg.get("answer", {}).get("abstain_min_score"),
        audit=audit,
        names={stage: stages[stage] for stage in registry.STAGES},
        **parts,
    )
