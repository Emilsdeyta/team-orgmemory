"""Contracts every registered implementation must meet. A new implementation is tested here
automatically as soon as it is registered; no test needs to be written to get these checks."""

import pytest

from orgmemory import registry
from orgmemory.access import AccessIndex
from orgmemory.query.components import FixedClockPlanner

QUESTIONS = [
    "What is the West pipeline budget?",
    "What is the litigation reserve?",
    "When is the town hall?",
    "gas desk positions",
    "board compensation",
]


@pytest.fixture(scope="module")
def plans(dev_cfg):
    from orgmemory.query.components import corpus_now

    planner = FixedClockPlanner(corpus_now(dev_cfg))
    return [planner.plan(q) for q in QUESTIONS]


@pytest.fixture(scope="module")
def readable_sets(toy_store, personas):
    index = AccessIndex(toy_store.messages.values())
    return {name: index.readable(p) for name, p in personas.items()}


def make(stage, name, toy_store, dev_cfg):
    return registry.create(stage, name, toy_store, dev_cfg)


@pytest.mark.parametrize("name", registry.names("retriever"))
def test_retriever_contract(name, toy_store, dev_cfg, plans, readable_sets):
    retriever = make("retriever", name, toy_store, dev_cfg)
    for readable in readable_sets.values():
        for plan in plans:
            out = retriever.retrieve(plan, readable, 3)
            assert len(out) <= 3
            assert {c.doc_id for c in out} <= readable, "retrievers must filter before ranking"
            scores = [c.score for c in out]
            assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("name", registry.names("expander"))
def test_expander_contract(name, toy_store, dev_cfg, plans, readable_sets):
    expander = make("expander", name, toy_store, dev_cfg)
    base = make("retriever", "token_overlap", toy_store, dev_cfg)
    for readable in readable_sets.values():
        for plan in plans:
            found = base.retrieve(plan, readable, 3)
            out = expander.expand(plan, found, readable)
            assert {c.doc_id for c in found} <= {c.doc_id for c in out}, "expansion keeps what it was given"
            assert {c.doc_id for c in out} <= readable, "graph neighbours must be readable too"


@pytest.mark.parametrize("name", registry.names("reranker"))
def test_reranker_contract(name, toy_store, dev_cfg, plans, readable_sets):
    reranker = make("reranker", name, toy_store, dev_cfg)
    base = make("retriever", "token_overlap", toy_store, dev_cfg)
    for plan in plans:
        found = base.retrieve(plan, readable_sets["ceo"], 5)
        out = reranker.rerank(plan, found)
        assert sorted(c.doc_id for c in out) == sorted(c.doc_id for c in found), "rerankers only reorder"
        scores = [c.score for c in out]
        assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("name", registry.names("resolver"))
def test_resolver_contract(name, toy_store, dev_cfg, plans, readable_sets):
    resolver = make("resolver", name, toy_store, dev_cfg)
    base = make("retriever", "token_overlap", toy_store, dev_cfg)
    for plan in plans:
        ranked = base.retrieve(plan, readable_sets["ceo"], 5)
        if not ranked:
            continue
        res = resolver.resolve(plan, ranked)
        given = {c.doc_id for c in ranked}
        for c in [res.as_of, res.current, *res.timeline]:
            assert c is None or c.doc_id in given, "resolvers choose among the candidates they get"


@pytest.mark.parametrize("name", registry.names("answerer"))
def test_answerer_contract(name, toy_store, dev_cfg, plans, readable_sets):
    answerer = make("answerer", name, toy_store, dev_cfg)
    base = make("retriever", "token_overlap", toy_store, dev_cfg)
    resolver = make("resolver", "top1", toy_store, dev_cfg)
    for plan in plans:
        ranked = base.retrieve(plan, readable_sets["analyst"], 5)
        if not ranked:
            continue
        a = answerer.answer(plan, resolver.resolve(plan, ranked), ranked)
        given = {c.doc_id for c in ranked}
        assert {d for _, ids in a.sentences for d in ids} <= given, "answers cite only what they were given"


def test_registry_rejects_unknown_names(toy_store, dev_cfg):
    with pytest.raises(KeyError):
        registry.create("retriever", "does-not-exist", toy_store, dev_cfg)
