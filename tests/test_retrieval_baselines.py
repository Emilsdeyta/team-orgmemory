"""B0–B2 baselines (issue #5): behaviour on the toy organisation and RRF against hand-computed values.

The generic checks (readable only, sorted, at most k) run for every registered retriever in
tests/test_contracts.py; these tests cover what is specific to each baseline.
"""

from datetime import datetime, timezone

import pytest

from orgmemory import registry
from orgmemory.access import AccessIndex
from orgmemory.query.components import FixedClockPlanner, corpus_now
from orgmemory.retrieval.chunk_index import ChunkIndex
from orgmemory.retrieval.fusion import rrf_fuse
from orgmemory.schemas import Candidate, Chunk, Message
from orgmemory.store import Store

D = datetime(2000, 1, 1, tzinfo=timezone.utc)


def cand(doc_id: str, **scores: float) -> Candidate:
    return Candidate(doc_id=doc_id, chunk_id=f"{doc_id}:0", date=D, group_id=doc_id, scores=scores)


@pytest.fixture(scope="module")
def planner(dev_cfg):
    return FixedClockPlanner(corpus_now(dev_cfg))


@pytest.fixture(scope="module")
def readable(toy_store, personas):
    index = AccessIndex(toy_store.messages.values())
    return {name: index.readable(p) for name, p in personas.items()}


@pytest.mark.parametrize("name", ["bm25s", "dense", "hybrid"])
def test_baselines_are_registered(name):
    assert name in registry.names("retriever")


@pytest.mark.parametrize("name", ["bm25s", "dense", "hybrid"])
def test_finds_both_versions_of_the_pipeline_budget(name, toy_store, dev_cfg, planner, readable):
    retriever = registry.create("retriever", name, toy_store, dev_cfg)
    top = [c.doc_id for c in retriever.retrieve(planner.plan("West pipeline budget"), readable["ceo"], 2)]
    assert set(top) == {"toy-01", "toy-02"}, "stage 1 must surface every version of a decision"


@pytest.mark.parametrize("name", ["bm25s", "dense", "hybrid"])
def test_restricted_asker_never_gets_the_best_unreadable_match(name, toy_store, dev_cfg, planner, readable):
    retriever = registry.create("retriever", name, toy_store, dev_cfg)
    # "Litigation reserve" (toy-03) is legal mail: the trader may not read it, so it must not appear
    # even though it is the best match in the corpus.
    out = retriever.retrieve(planner.plan("litigation reserve"), readable["trader"], 5)
    assert "toy-03" not in {c.doc_id for c in out}
    assert {c.doc_id for c in out} <= readable["trader"]


def test_bm25_returns_nothing_when_no_word_matches(toy_store, dev_cfg, planner, readable):
    retriever = registry.create("retriever", "bm25s", toy_store, dev_cfg)
    assert retriever.retrieve(planner.plan("zebra xylophone"), readable["ceo"], 5) == []


def test_hybrid_keeps_the_input_scores_and_ends_with_rrf(toy_store, dev_cfg, planner, readable):
    retriever = registry.create("retriever", "hybrid", toy_store, dev_cfg)
    best = retriever.retrieve(planner.plan("West pipeline budget"), readable["ceo"], 1)[0]
    assert list(best.scores)[-1] == "rrf"
    assert {"bm25", "dense"} <= set(best.scores)
    assert best.score == best.scores["rrf"]


def test_rrf_matches_hand_computed_scores():
    bm25 = [cand("a", bm25=9.0), cand("b", bm25=5.0), cand("c", bm25=1.0)]
    dense = [cand("b", dense=0.9), cand("d", dense=0.8), cand("a", dense=0.1)]
    out = rrf_fuse([bm25, dense], k=60)
    expected = {
        "a": 1 / 61 + 1 / 63,
        "b": 1 / 62 + 1 / 61,
        "c": 1 / 63,
        "d": 1 / 62,
    }
    assert [c.doc_id for c in out] == ["b", "a", "d", "c"]
    for c in out:
        assert c.scores["rrf"] == pytest.approx(expected[c.doc_id])
    assert out[0].scores == {"bm25": 5.0, "dense": 0.9, "rrf": pytest.approx(expected["b"])}


def test_rrf_breaks_ties_by_doc_id():
    out = rrf_fuse([[cand("z")], [cand("y")]], k=60)
    assert [c.doc_id for c in out] == ["y", "z"]


def _message(doc_id: str) -> Message:
    return Message(
        doc_id=doc_id, tenant="t", source="email", date=D, sender="s@x", recipients=(), subject="",
        body="", thread_id=doc_id, group_id=doc_id, split="train", participants=frozenset(),
        departments=frozenset(),
    )


def test_message_score_is_its_best_chunk():
    import numpy as np

    store = Store(
        [_message("m1"), _message("m2")],
        chunks=[Chunk("m1:0", "m1", ""), Chunk("m1:1", "m1", ""), Chunk("m2:0", "m2", "")],
    )
    index = ChunkIndex(store)
    out = index.top_messages(np.array([0.2, 0.9, 0.5]), frozenset({"m1", "m2"}), 2, "s")
    assert [(c.doc_id, c.chunk_id, c.score) for c in out] == [("m1", "m1:1", 0.9), ("m2", "m2:0", 0.5)]
    # m1 unreadable: its 0.9 chunk must not count, so m2 is the only result.
    out = index.top_messages(np.array([0.2, 0.9, 0.5]), frozenset({"m2"}), 2, "s")
    assert [c.doc_id for c in out] == ["m2"]
