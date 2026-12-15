"""M2 rerankers without a model (#15), and per-seed checkpoints."""

from datetime import datetime, timezone

import numpy as np

from orgmemory.retrieval.dense import checkpoint_fingerprint
from orgmemory.retrieval.rerank import M2Reranker, select_for_scoring
from orgmemory.schemas import Candidate, Chunk, QueryPlan, TimeWindow
from orgmemory.store import Store
from orgmemory.utils.config import for_seed, load_config

NOW = datetime(2002, 6, 25, tzinfo=timezone.utc)
PLAN = QueryPlan("budget", NOW, TimeWindow(NOW, NOW), "current", False)


def cand(i, via="retrieval"):
    return Candidate(
        f"d{i}", f"d{i}:0", datetime(2000, 6, 15, tzinfo=timezone.utc), "g", via, {"rrf": 1.0 / (i + 1)}
    )


class Scorer:
    def __init__(self):
        self.passages = []

    def score(self, query, passages):
        self.passages = passages
        return np.linspace(0.1, 0.9, len(passages))


def store(n):
    return Store([], [Chunk(f"d{i}:0", f"d{i}", f"2000-06-15 | a@x | s\nbody {i}") for i in range(n)])


def test_graph_versions_keep_their_places():
    cands = [cand(i) for i in range(50)] + [cand(i, "graph:supersedes") for i in range(50, 70)]
    scored, rest = select_for_scoring(cands, 30, 10)
    assert [c.doc_id for c in scored] == [f"d{i}" for i in [*range(20), *range(50, 60)]]
    assert len(scored) + len(rest) == 70
    assert len(select_for_scoring(cands[:50], 30, 10)[0]) == 30  # unused graph places go to retrieval
    assert len(select_for_scoring(cands[45:], 30, 10)[0]) == 25


def test_rerank_keeps_every_candidate_and_unscored_ones_stay_below():
    scorer = Scorer()
    out = M2Reranker(store(5), scorer, "m2_text", max_candidates=3).rerank(PLAN, [cand(i) for i in range(5)])
    assert [c.doc_id for c in out] == ["d2", "d1", "d0", "d3", "d4"]
    assert all(a.score > b.score for a, b in zip(out, out[1:], strict=False))
    assert out[3].score < 0 < out[2].score


def test_only_m2_time_reads_the_date_as_words():
    for variant, start in (("m2_text", "2000-06-15 |"), ("m2_time", "[ref: 25 Jun 2002] [doc: 15 Jun 2000")):
        scorer = Scorer()
        M2Reranker(store(1), scorer, variant).rerank(PLAN, [cand(0)])
        assert scorer.passages[0].startswith(start)


def test_checkpoint_fingerprint_follows_the_weights(tmp_path):
    assert checkpoint_fingerprint("BAAI/bge-base-en-v1.5") is None
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"one")
    first = checkpoint_fingerprint(str(tmp_path))
    weights.write_bytes(b"two")
    assert first and checkpoint_fingerprint(str(tmp_path)) != first


def test_trained_ablation_rows_load_the_checkpoint_of_their_seed():
    cfg = load_config("configs/ablation/row_10_full.yaml")
    for seed in (13, 2026):
        filled = for_seed(cfg, seed)
        assert filled["retrieval"]["dense"] == f"checkpoints/m1/seed{seed}"
        assert filled["rerank"]["m2_time"] == f"checkpoints/m2_time/seed{seed}"
    assert "{seed}" in cfg["retrieval"]["dense"]  # the input is not changed
