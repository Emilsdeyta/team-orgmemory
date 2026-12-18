"""The question-answering pipeline: one object, used by both the API and the evaluation harness.

    plan → readable set → retrieve → expand → rerank → (abstain) → resolve → answer

Each stage is an interface below; implementations live in each module's `components.py` and are
chosen by name in the config (`pipeline:` block). After every stage the pipeline checks that nothing
outside the asker's readable set got through (docs/ARCHITECTURE.md §4.1).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Protocol

from orgmemory import access, registry
from orgmemory.access import AccessIndex
from orgmemory.schemas import Answer, Candidate, Principal, QueryPlan, Resolution
from orgmemory.store import Store
from orgmemory.utils.config import threshold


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
    log_questions: bool = False  # audit events carry the question text only when the config says so
    names: dict[str, str] = field(default_factory=dict)

    def _front(self, text: str, principal: Principal, timings: dict[str, float]):
        """Plan, retrieve, expand, rerank and resolve: everything before the answerer."""

        def timed(stage: str, fn, *args):
            t0 = time.perf_counter()
            out = fn(*args)
            timings[stage] = round((time.perf_counter() - t0) * 1000, 2)
            return out

        readable = self.access_index.readable(principal)
        plan = timed("plan", self.planner.plan, text)
        found = timed("retrieve", self.retriever.retrieve, plan, readable, self.candidates)
        access.check("retriever", (c.doc_id for c in found), readable)
        found = timed("expand", self.expander.expand, plan, found, readable)
        access.check("expander", (c.doc_id for c in found), readable)
        ranked = timed("rerank", self.reranker.rerank, plan, found)
        access.check("reranker", (c.doc_id for c in ranked), readable)
        if not ranked or (self.abstain_min_score is not None and ranked[0].score < self.abstain_min_score):
            return plan, readable, ranked, None
        resolution = timed("resolve", self.resolver.resolve, plan, ranked)
        versions = [c for c in (resolution.as_of, resolution.current, *resolution.timeline) if c is not None]
        access.check("resolver", (c.doc_id for c in versions), readable)
        return plan, readable, ranked, resolution

    def _audit(self, endpoint: str, principal: Principal, text: str, found: bool, cited, timings) -> None:
        if self.audit is None:
            return
        event = {
            "endpoint": endpoint,
            "user": principal.user_id,
            "role": principal.role,
            "found": found,
            "cited": sorted(set(cited)),
            "ms": round(sum(timings.values()), 2),
        }
        if self.log_questions:
            event["question"] = text
        self.audit(event)

    def resolve(self, text: str, principal: Principal) -> Answer:
        """The fast part of /ask without the answerer: plan, sources and the version timeline."""
        timings: dict[str, float] = {}
        plan, _, ranked, resolution = self._front(text, principal, timings)
        answer = Answer(found=resolution is not None, sentences=[], resolution=resolution)
        answer.scope, answer.timings_ms, answer.plan = access.access_scope(principal), timings, plan
        cited = [c.doc_id for c in resolution.timeline] if resolution else []
        self._audit("timeline", principal, text, answer.found, cited, timings)
        return answer

    def ask_steps(self, text: str, principal: Principal) -> Iterator[tuple[str, Answer]]:
        """/ask in two steps for the streaming UI: ("front", versions without an answer), then
        ("answer", the full answer). The answerer is the slow stage, so the sources and the change
        banner can be shown first. One audit event, after the answer."""
        timings: dict[str, float] = {}
        scope = access.access_scope(principal)
        plan, readable, ranked, resolution = self._front(text, principal, timings)
        front = Answer(found=resolution is not None, sentences=[], resolution=resolution, scope=scope)
        front.timings_ms, front.plan = dict(timings), plan
        yield "front", front
        if resolution is None:
            answer = not_found(scope)
        else:
            t0 = time.perf_counter()
            answer = self.answerer.answer(plan, resolution, ranked)
            timings["answer"] = round((time.perf_counter() - t0) * 1000, 2)
            answer.scope = scope
            access.check("answerer", (d for _, ids in answer.sentences for d in ids), readable)
        answer.timings_ms, answer.plan = timings, plan
        cited = [d for _, ids in answer.sentences for d in ids]
        self._audit("ask", principal, text, answer.found, cited, timings)
        yield "answer", answer

    def ask(self, text: str, principal: Principal) -> Answer:
        *_, (_, answer) = self.ask_steps(text, principal)
        return answer


def build_pipeline(cfg: dict, store: Store | None = None, audit: AuditSink | None = None) -> Pipeline:
    """Build the pipeline the config describes; `store` defaults to the config's corpus."""
    if store is None:
        store = Store.from_config(cfg)
    stages = cfg["pipeline"]
    parts = {stage: registry.create(stage, stages[stage], store, cfg) for stage in registry.STAGES}
    return Pipeline(
        store=store,
        access_index=AccessIndex(store.messages.values()),
        candidates=stages.get("candidates", 50),
        abstain_min_score=threshold(cfg.get("answer", {}).get("abstain_min_score")),
        audit=audit if cfg.get("access", {}).get("audit", True) else None,
        log_questions=bool(cfg.get("access", {}).get("log_questions", False)),
        names={stage: stages[stage] for stage in registry.STAGES},
        **parts,
    )
