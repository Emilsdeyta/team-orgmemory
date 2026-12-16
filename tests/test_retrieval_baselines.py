"""B0–B2 baselines (issue #5): behaviour on the toy organisation and RRF against hand-computed values.

The generic checks (readable only, sorted, at most k) run for every registered retriever in
tests/test_contracts.py; these tests cover what is specific to each baseline.
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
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


# ----------------------------------------------------------------- FAISS dense search


class FixedEncoder:
    """Returns preset unit vectors, so FAISS results can be compared with a brute-force ranking."""

    name = "fixed-test-encoder"

    def __init__(self, corpus: np.ndarray, query: np.ndarray) -> None:
        self.corpus, self.query, self.corpus_calls = corpus, query, 0

    def encode_corpus(self, texts):
        self.corpus_calls += 1
        return self.corpus[: len(texts)]

    def encode_query(self, text):
        return self.query


def _random_store(n_docs: int, chunks_per_doc: int, dim: int, seed: int = 0):

    rng = np.random.default_rng(seed)
    docs = [f"m{i:03d}" for i in range(n_docs)]
    chunks = [Chunk(f"{d}:{j}", d, f"text {d} {j}") for d in docs for j in range(chunks_per_doc)]
    vecs = rng.normal(size=(len(chunks), dim)).astype("float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    query = rng.normal(size=dim).astype("float32")
    query /= np.linalg.norm(query)
    return Store([_message(d) for d in docs], chunks=chunks), docs, vecs, query


@pytest.mark.parametrize("k", [1, 5, 20])
@pytest.mark.parametrize("share_readable", [1.0, 0.3, 0.05])
def test_faiss_search_matches_brute_force_ranking(k, share_readable):

    from orgmemory.retrieval.dense import DenseRetriever

    store, docs, vecs, query = _random_store(n_docs=60, chunks_per_doc=3, dim=16)
    rng = np.random.default_rng(1)
    readable = frozenset(d for d in docs if rng.random() < share_readable) or frozenset({docs[0]})

    retriever = DenseRetriever(store, FixedEncoder(vecs, query))
    got = retriever.retrieve(SimpleNamespace(text="q"), readable, k)  # the fixed encoder ignores the text

    chunk_index = ChunkIndex(store)
    expected = chunk_index.top_messages(vecs @ query, readable, k, "dense")
    assert [c.doc_id for c in got] == [c.doc_id for c in expected]
    assert [c.chunk_id for c in got] == [c.chunk_id for c in expected]
    assert [c.score for c in got] == pytest.approx([c.score for c in expected], abs=1e-5)
    assert {c.doc_id for c in got} <= readable


def test_dense_index_is_cached_with_manifest_and_rebuilt_when_the_corpus_changes(tmp_path):
    import json

    from orgmemory.retrieval.dense import DenseRetriever

    store, _, vecs, query = _random_store(n_docs=5, chunks_per_doc=2, dim=8)
    encoder = FixedEncoder(vecs, query)
    DenseRetriever(store, encoder, cache_dir=tmp_path)
    DenseRetriever(store, encoder, cache_dir=tmp_path)
    assert encoder.corpus_calls == 1, "the second build must read the cached index"

    manifests = list(tmp_path.glob("*.json"))
    assert len(manifests) == 1 and len(list(tmp_path.glob("*.faiss"))) == 1
    manifest = json.loads(manifests[0].read_text())
    assert manifest["encoder"] == encoder.name
    assert (manifest["chunks"], manifest["dim"], manifest["index"]) == (10, 8, "IndexFlatIP")

    smaller, _, _, _ = _random_store(n_docs=4, chunks_per_doc=2, dim=8)
    DenseRetriever(smaller, encoder, cache_dir=tmp_path)
    assert encoder.corpus_calls == 2, "a different corpus must be re-encoded"


def test_int8_export_reads_the_index_of_the_checkpoint_it_came_from(tmp_path):
    from orgmemory.retrieval.dense import DenseRetriever

    def encoder(name, weights, source=None):
        e = FixedEncoder(vecs, query)
        e.name, e.weights_sha256, e.source_sha256 = name, weights, source
        return e

    store, _, vecs, query = _random_store(n_docs=5, chunks_per_doc=2, dim=8)
    DenseRetriever(store, encoder("m1", "full"), cache_dir=tmp_path)
    int8 = encoder("m1.onnx", "int8", source="full")
    DenseRetriever(store, int8, cache_dir=tmp_path)
    assert int8.corpus_calls == 0
    other = encoder("other.onnx", "int8b", source="another checkpoint")
    DenseRetriever(store, other, cache_dir=tmp_path)
    assert other.corpus_calls == 1, "the index of a different model must never be used"

    smaller, _, _, _ = _random_store(n_docs=4, chunks_per_doc=2, dim=8)
    DenseRetriever(smaller, int8, cache_dir=tmp_path)
    assert int8.corpus_calls == 1, "a different corpus must be re-encoded"
