"""Temporal graph, graph expansion and the temporal resolver (#16, #17, #34)."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from orgmemory.graph.temporal import GraphExpander, TemporalGraph, TemporalResolver
from orgmemory.schemas import Candidate, Message, QueryPlan, TimeWindow
from orgmemory.store import Store


def _d(month: int) -> datetime:
    return datetime(2001, month, 1, tzinfo=timezone.utc)


def _msg(doc_id, month, thread, group, body):
    return Message(
        doc_id=doc_id, tenant="t", source="enron", date=_d(month), sender="a@x", recipients=("b@x",),
        subject="Garage", body=body, thread_id=thread, group_id=group, split="test",
        participants=frozenset({"a@x", "b@x"}), departments=frozenset({"ops"}),
    )  # fmt: skip


@pytest.fixture
def store():
    return Store(
        [
            _msg("mar", 3, "t1", "g1", "The garage opens in March."),
            _msg("apr", 4, "t1", "g1", "Thanks, noted the garage date."),
            _msg("jun", 6, "t2", "g2", "Correction: the garage now opens in June instead of March."),
            _msg("secret", 6, "t1", "g1", "Private note about the garage budget."),
            _msg("other", 5, "t9", "g9", "Lunch menu for Friday."),
        ]
    )


EDGES = [("jun", "mar", 0.8, 0), ("jun", "other", 0.3, 1)]


def _cand(store, doc, score):
    m = store.messages[doc]
    return Candidate(doc_id=doc, chunk_id=f"{doc}:0", date=m.date, group_id=m.group_id, scores={"m2": score})


def _plan(month=12, intent="current"):
    return QueryPlan("When does the garage open?", _d(12), TimeWindow(_d(month), _d(month)), intent, True)


def test_expander_adds_readable_thread_and_top_hint_neighbours(store):
    g = TemporalGraph(store, EDGES)
    readable = frozenset({"mar", "apr", "jun", "other"})  # not "secret"
    out = GraphExpander(g).expand(_plan(), [_cand(store, "mar", 0.9)], readable)
    assert out[0].doc_id == "mar"
    added = {c.doc_id: c.via for c in out[1:]}
    assert added == {
        "apr": "graph:thread",
        "jun": "graph:supersedes",
    }  # "other" is rank 1, "secret" unreadable
    assert all(c.chunk_id == f"{c.doc_id}:0" for c in out)
    assert len(GraphExpander(g, max_added=1).expand(_plan(), [_cand(store, "mar", 0.9)], readable)) == 2


def test_resolver_as_of_and_current_within_the_group(store):
    r = TemporalResolver(TemporalGraph(store, EDGES))
    ranked = [_cand(store, "mar", 0.9), _cand(store, "apr", 0.5), _cand(store, "jun", 0.8)]
    res = r.resolve(_plan(month=3, intent="as_of"), ranked)
    assert res.as_of.doc_id == "mar" and res.current.doc_id == "apr"  # jun is in another group
    assert res.changed and [c.doc_id for c in res.timeline] == ["mar", "apr"]


def test_resolver_follows_supersedes_edges_only_above_the_threshold(store):
    g = TemporalGraph(store, EDGES)
    ranked = [_cand(store, "mar", 0.9), _cand(store, "jun", 0.8)]
    res = TemporalResolver(g, min_sup=0.5).resolve(_plan(month=4, intent="as_of"), ranked)
    assert res.as_of.doc_id == "mar" and res.current.doc_id == "jun" and res.changed
    strict = TemporalResolver(g, min_sup=0.9).resolve(_plan(month=4), ranked)
    assert strict.current.doc_id == "mar" and not strict.changed


def test_changed_needs_a_supersedes_path_when_edges_are_used(store):
    g = TemporalGraph(store, EDGES)
    ranked = [_cand(store, "mar", 0.9), _cand(store, "apr", 0.6)]
    res = TemporalResolver(g, min_sup=0.5).resolve(_plan(month=3), ranked)
    assert res.current.doc_id == "apr" and not res.changed  # a later reply, not a supersedes chain


def test_resolver_relevance_threshold_and_nothing_relevant(store):
    r = TemporalResolver(TemporalGraph(store), min_rel=0.7)
    res = r.resolve(_plan(), [_cand(store, "mar", 0.9), _cand(store, "apr", 0.5)])
    assert res.current.doc_id == "mar" and not res.changed
    empty = r.resolve(_plan(), [_cand(store, "apr", 0.5)])
    assert empty.as_of is None and empty.current is None and empty.timeline == []
    before = TemporalResolver(TemporalGraph(store)).resolve(
        _plan(month=1, intent="as_of"), [_cand(store, "mar", 0.9)]
    )
    assert before.as_of is None and before.current.doc_id == "mar"  # nothing decided yet in January


def test_graph_from_config_reads_miner_hints_and_requires_the_file(store, tmp_path):
    path = tmp_path / "cc.parquet"
    pd.DataFrame(
        {"new_id": ["jun"], "hint_ids": [["mar", "other"]], "hint_similarity": [[0.8, 0.3]]}
    ).to_parquet(path)
    g = TemporalGraph.from_config(store, {"graph": {"change_candidates": str(path)}})
    assert g.supersedes_edges("mar", 0.5) == ["jun"] and g.supersedes_edges("jun", 0.0, max_rank=1) == ["mar"]
    assert TemporalGraph.from_config(store, {}) is g  # built once per store
    with pytest.raises(FileNotFoundError, match="make changes"):
        TemporalGraph.from_config(Store([]), {"graph": {"change_candidates": str(tmp_path / "missing")}})


def test_tuned_chain_drops_replies_and_links_by_subject(store):
    g = TemporalGraph(store)  # no supersedes edges: "jun" can only join through its subject
    plan = QueryPlan(
        "When does the garage open, March or June?", _d(12), TimeWindow(_d(4), _d(4)), "as_of", True
    )
    ranked = [_cand(store, d, s) for d, s in (("apr", 0.9), ("mar", 0.8), ("jun", 0.7))]

    legacy = TemporalResolver(g).resolve(plan, ranked)
    assert legacy.as_of.doc_id == "apr" and legacy.current.doc_id == "apr"  # the "Thanks" reply wins

    tuned = TemporalResolver(g, own_text_ratio=0.75, anchor_from=2, subject_link=0.5).resolve(plan, ranked)
    assert tuned.as_of.doc_id == "mar" and tuned.current.doc_id == "jun" and tuned.changed
    assert [c.doc_id for c in tuned.timeline] == ["mar", "jun"]

    no_subject = TemporalResolver(g, own_text_ratio=0.75, anchor_from=2).resolve(plan, ranked)
    assert [c.doc_id for c in no_subject.timeline] == ["mar"]  # other group, no edge, no subject link
