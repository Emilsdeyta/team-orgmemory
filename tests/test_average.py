"""Averaging trained weights with the zero-shot model, and M2 in the dev evaluation (#14, #15)."""

import json

import pytest

from orgmemory import registry
from orgmemory.retrieval.average import average_state, main
from orgmemory.retrieval.eval_dev import Reranked
from orgmemory.retrieval.rerank import make_m2


def test_average_state_mixes_floats_and_keeps_other_buffers():
    torch = pytest.importorskip("torch")
    base = {"w": torch.tensor([0.0, 2.0]), "position_ids": torch.tensor([0, 1])}
    tuned = {"w": torch.tensor([1.0, 4.0]), "position_ids": torch.tensor([0, 1])}
    assert average_state(base, tuned)["w"].tolist() == [0.5, 3.0]
    assert average_state(base, tuned, share=0.25)["w"].tolist() == [0.25, 2.5]
    assert average_state(base, tuned)["position_ids"].tolist() == [0, 1]
    assert tuned["w"].tolist() == [1.0, 4.0]  # the inputs stay as they were


def test_average_state_refuses_another_architecture_and_a_bad_share():
    with pytest.raises(ValueError, match="keys differ"):
        average_state({"a": 1}, {"b": 1})
    with pytest.raises(ValueError, match="share"):
        average_state({}, {}, share=1.5)


def test_average_never_overwrites_the_trained_checkpoint(tmp_path):
    with pytest.raises(SystemExit):
        main(["m1", str(tmp_path), str(tmp_path)])


def test_reranked_retriever_orders_by_m2_and_loses_nothing(toy_store, dev_cfg):
    registry.load_components()
    planner = registry.create("planner", dev_cfg["pipeline"]["planner"], toy_store, dev_cfg)
    retriever = registry.create("retriever", "bm25s", toy_store, dev_cfg)
    cfg = json.loads(json.dumps(dev_cfg, default=str))
    cfg["rerank"]["model"] = "overlap"
    plan = planner.plan("What is the pipeline budget?")
    readable = frozenset(toy_store.messages)
    plain = [c.doc_id for c in retriever.retrieve(plan, readable, 50)]
    found = Reranked(retriever, make_m2(toy_store, cfg, "m2_time")).retrieve(plan, readable, 50)
    assert sorted(c.doc_id for c in found) == sorted(plain)
    scores = [c.scores["m2"] for c in found]
    assert scores == sorted(scores, reverse=True)
