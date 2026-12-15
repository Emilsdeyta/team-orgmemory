"""Training examples for M1 and M2 (#14, #15), without any model."""

import json
import random
from datetime import datetime, timezone

import pytest

from orgmemory.retrieval import train_data as td
from orgmemory.retrieval.train_m2 import load_mined, pairs_sha256


def day(d):
    return datetime(2001, 5, d, tzinfo=timezone.utc)


NOW = datetime(2002, 6, 25, tzinfo=timezone.utc)
CHUNKS = td.ChunkTexts(
    {
        "q": ["2001-05-01 | a@x | Budget\nWhat is the budget?"],
        "p": [
            "2001-05-02 | b@x | Budget\nhello there",
            "2001-05-02 | b@x | Budget\nthe pipeline budget is 2M",
        ],
        "p2": ["2001-05-02 | b@x | FW\nthe pipeline budget is 2M"],
        "n1": ["2001-05-03 | c@x | Gas\ngas budget"],
        "n2": ["2001-05-04 | c@x | Power\npower budget"],
        "old": ["2001-04-01 | b@x | Budget\nthe pipeline budget is 3M"],
    }
)
DATES = {"q": day(1), "p": day(2), "p2": day(2), "n1": day(3), "n2": day(4)}


def l1(pos="p"):
    return {
        "query": "what is the pipeline budget",
        "query_doc_id": "q",
        "query_date": day(1).isoformat(),
        "pos_doc_id": pos,
        "neg_doc_ids": ["n1", "n2"],
    }


L3 = {"query": "why?", "pos_text": "because", "neg_texts": ["x", "y"]}
L4 = {
    "query": "pipeline budget",
    "pos_doc_id": "p",
    "pos_date": day(2).isoformat(),
    "negatives": [
        {"doc_id": "old", "date": "2001-04-01T00:00:00+00:00", "kind": "stale"},
        {"doc_id": "n2", "date": day(4).isoformat(), "kind": "future"},
    ],
}


def test_a_message_is_shown_by_its_best_chunk():
    assert CHUNKS.best("p", "pipeline budget").endswith("2M")
    assert CHUNKS.best("p", "zebra").endswith("hello there")


def test_chunk_table_must_cover_the_labels(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps({"chunk_id": "a:0", "doc_id": "a", "text": "t"}) + "\n")
    assert td.ChunkTexts.load(path, {"a"}).first("a") == "t"
    with pytest.raises(ValueError, match="no chunk"):
        td.ChunkTexts.load(path, {"a", "b"})


def test_subject_queries_do_not_see_their_answer_in_the_header():
    l2 = [{"query": "budget", "pos_doc_id": "p"}]
    rows = td.m1_datasets([], l2, [], CHUNKS)["l2"]
    assert rows == [{"query": "budget", "positive": "2001-05-02 | b@x | \nhello there"}]


def test_near_copies_give_one_pair():
    clusters = {"p": "c", "p2": "c"}
    both = [l1("p"), l1("p2")]
    assert len(td.m1_datasets(both, [], [], CHUNKS)["l1"]) == 2
    assert len(td.m1_datasets(both, [], [], CHUNKS, clusters=clusters)["l1"]) == 1


def test_m2_variants_differ_only_in_the_time_words():
    groups = td.m2_groups([l1()], [L3], [L4], CHUNKS, DATES, {"q": ["n1", "n2"]}, now=NOW, seed=1)
    text, timed = td.m2_rows(groups, "m2_text"), td.m2_rows(groups, "m2_time")
    assert len(text) == len(timed) == 9  # 1 + 2 from each of L1, L3 and L4
    for a, b in zip(text, timed, strict=True):
        assert (a["query"], a["label"]) == (b["query"], b["label"])
        assert b["passage"].endswith(a["passage"])
        assert "[ref:" not in a["passage"]
    tagged = sum(r["passage"].startswith("[ref:") for r in timed)
    assert tagged == 6  # every Enron passage; QMSum has no dates
    with pytest.raises(ValueError, match="unknown M2 variant"):
        td.passage_text("x", None, "m2")


def test_groups_depend_on_the_seed_and_not_on_the_variant():
    args = ([l1()], [L3], [L4], CHUNKS, DATES, {"q": ["n1", "n2"]})
    first, again = (td.m2_groups(*args, now=NOW, seed=1) for _ in range(2))
    assert first == again and pairs_sha256(first) == pairs_sha256(again)


def test_guarded_negatives_stop_m2_training(tmp_path):
    path = tmp_path / "mined.jsonl"
    path.write_text(json.dumps({"query_doc_id": "q", "neg_doc_ids": ["n1"]}) + "\n")
    assert load_mined(path, {"z"}) == {"q": ["n1"]}
    with pytest.raises(ValueError, match="guarded"):
        load_mined(path, {"n1"})


def test_windows_look_like_the_planners_and_keep_the_positive_right():
    rng = random.Random(0)
    current = [td.question_window(day(2), rng, now=NOW, current_share=1.0) for _ in range(5)]
    assert current == [(NOW, NOW)] * 5
    for _ in range(300):
        start, end = td.question_window(day(2), rng, now=NOW, current_share=0.0, before=day(4))
        assert start <= end and day(2) <= end < day(4)  # the next version is always after the window
        start, end = td.question_window(day(2), rng, now=NOW, current_share=0.0)
        assert day(2) <= end <= NOW


def test_the_shortcut_check_sees_a_window_that_gives_the_answer_away():
    def group(pos, neg):
        tag = "[ref: x] [doc: 01 May 2001, {}]"
        return td.RankingGroup(
            "l1",
            "q",
            td.Passage("p", tag.format(pos)),
            tuple(td.Passage("n", tag.format(neg)) for _ in range(3)),
        )

    leaky = [group("inside ref, same day", "before ref, >1 year")] * 4
    fair = [group("before ref, >1 year", "before ref, >1 year")] * 4
    assert td.tag_only_top1(leaky, leaky) == {"l1": 100.0, "l1_chance": 25.0}
    assert td.tag_only_top1(fair, fair) == {"l1": 25.0, "l1_chance": 25.0}
