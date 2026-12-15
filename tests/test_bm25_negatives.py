"""BM25 hard negatives for the L1 labels (#5 -> #11): the allowed set and the file the labels read."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from orgmemory.labels.qa_pairs import L1Pair, build_l1_pairs, load_precomputed_negatives
from orgmemory.retrieval.bm25 import Bm25Retriever
from orgmemory.retrieval.negatives import (
    NegativeQuery,
    l1_queries,
    main,
    mine_negatives,
    quote_replies,
    write_negatives,
)
from orgmemory.store import Store, message_from_dict, write_jsonl

QUESTION = "What is the approved pipeline budget for phase one?"
REPLY = "The board approved the pipeline budget for phase one at 1.5 million dollars in May."

# doc_id, group, date, sender, to, subject, body
DOCS = [
    ("q1", "g_q", (2001, 2, 1), "alice@enron.com", ["bob@enron.com"], "Pipeline budget", QUESTION),
    ("r1", "g_q", (2001, 2, 2), "bob@enron.com", ["alice@enron.com"], "RE: Pipeline budget", REPLY),
    # A quote reply too short to be an L1 positive; its neighbour nbr2 may still answer the question.
    (
        "r_short",
        "g_q",
        (2001, 2, 2),
        "bob@enron.com",
        ["alice@enron.com"],
        "RE: Pipeline budget",
        "Approved.",
    ),
    (
        "nbr2",
        "g_nbr2",
        (2001, 1, 7),
        "carl@enron.com",
        ["dina@enron.com"],
        "Pipeline budget",
        "Approved: the pipeline budget for phase one is approved.",
    ),
    (
        "same",
        "g_q",
        (2001, 3, 1),
        "bob@enron.com",
        ["alice@enron.com"],
        "Pipeline budget",
        "Revised: the approved pipeline budget for phase one is now 2 million.",
    ),
    (
        "a",
        "g_a",
        (2001, 1, 5),
        "carl@enron.com",
        ["dina@enron.com"],
        "Pipeline budget phase one",
        "Is the pipeline budget for phase one approved? The approved budget matters.",
    ),
    (
        "b",
        "g_b",
        (2001, 1, 6),
        "carl@enron.com",
        ["dina@enron.com"],
        "Gas storage",
        "The storage budget was discussed at length with the gas desk.",
    ),
    (
        "nbr",
        "g_nbr",
        (2001, 1, 7),
        "carl@enron.com",
        ["dina@enron.com"],
        "Pipeline budget",
        "What is the approved pipeline budget for phase one, again?",
    ),
    (
        "val",
        "g_val",
        (2001, 1, 8),
        "carl@enron.com",
        ["dina@enron.com"],
        "Pipeline budget",
        "The approved pipeline budget for phase one is final.",
    ),
    (
        "test",
        "g_test",
        (2001, 1, 9),
        "carl@enron.com",
        ["dina@enron.com"],
        "Pipeline budget",
        "The approved pipeline budget for phase one is final.",
    ),
    (
        "none",
        "g_none",
        (2001, 1, 10),
        "carl@enron.com",
        ["dina@enron.com"],
        "Lunch",
        "See you at noon for lunch downstairs.",
    ),
]
SPLITS = {
    "g_q": "train",
    "g_a": "train",
    "g_b": "train",
    "g_nbr": "train",
    "g_nbr2": "train",
    "g_none": "train",
    "g_val": "val",
    "g_test": "test",
}
NEIGHBOURS = {"q1": {"nbr"}, "nbr": {"q1"}, "r_short": {"nbr2"}, "nbr2": {"r_short"}}


def _clean_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "doc_id": d,
                "date": datetime(*ymd, 10, tzinfo=timezone.utc),
                "sender": s,
                "to": to,
                "cc": [],
                "subject": subj,
                "body": body,
            }
            for d, _, ymd, s, to, subj, body in DOCS
        ]
    )


def _threads_df() -> pd.DataFrame:
    rows = []
    for d, g, *_ in DOCS:
        parent, rule = ("q1", "quote") if d in {"r1", "r_short"} else (None, "root")
        rows.append(
            {"doc_id": d, "parent_id": parent, "link_rule": rule, "thread_id": f"t_{g}", "group_id": g}
        )
    return pd.DataFrame(rows)


def _neighbours_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"doc_id": "q1", "neighbour_ids": ["nbr"], "similarity": [0.9]},
            {"doc_id": "r_short", "neighbour_ids": ["nbr2"], "similarity": [0.9]},
        ]
    )


def _store() -> Store:
    return Store(
        message_from_dict(
            {
                "doc_id": d,
                "tenant": "enron",
                "source": "email",
                "date": f"{ymd[0]}-{ymd[1]:02d}-{ymd[2]:02d}",
                "sender": s,
                "recipients": to,
                "subject": subj,
                "body": body,
                "group_id": g,
                "split": SPLITS[g],
            }
        )
        for d, g, ymd, s, to, subj, body in DOCS
    )


def _doc_groups() -> dict[str, str]:
    return {d: g for d, g, *_ in DOCS}


def _query(**kw) -> NegativeQuery:
    base = dict(
        query_doc_id="q1",
        split="train",
        text=f"Pipeline budget: {QUESTION}",
        exclude_groups=frozenset({"g_q"}),
        exclude_docs=frozenset({"q1", "r1", "nbr", "r_short", "nbr2"}),
    )
    return NegativeQuery(**{**base, **kw})


def test_negatives_come_from_other_groups_of_the_same_split_outside_the_neighbours():
    (row,) = mine_negatives(Bm25Retriever(_store()), [_query()], _doc_groups(), SPLITS)
    # same group (q1, r1, same), neighbour (nbr), other splits (val, test), no shared word (none): never.
    assert row["neg_doc_ids"] == ["a", "b"]
    assert row["neg_scores"][0] > row["neg_scores"][1] > 0
    assert row["query_doc_id"] == "q1" and row["split"] == "train"


def test_val_questions_get_val_negatives_only():
    q = _query(query_doc_id="x", split="val", exclude_groups=frozenset(), exclude_docs=frozenset())
    (row,) = mine_negatives(Bm25Retriever(_store()), [q], _doc_groups(), SPLITS)
    assert row["neg_doc_ids"] == ["val"]


def test_k_and_ties_broken_by_doc_id():
    # a and b get identical texts in two other train groups, so only the doc_id can order them.
    groups = {**_doc_groups(), "a": "g_twin", "b": "g_twin2"}
    twin_text = "pipeline budget"
    msgs = [m for d, m in _store().messages.items() if d not in {"a", "b"}]
    for d in ("b", "a"):
        msgs.append(
            message_from_dict(
                {
                    "doc_id": d,
                    "tenant": "enron",
                    "source": "email",
                    "date": "2001-01-05",
                    "sender": "c@x.org",
                    "subject": "",
                    "body": twin_text,
                }
            )
        )
    splits = {**SPLITS, "g_twin": "train", "g_twin2": "train"}
    retriever = Bm25Retriever(Store(msgs))
    (row,) = mine_negatives(retriever, [_query()], groups, splits, k=5)
    assert row["neg_doc_ids"][:2] == ["a", "b"] and row["neg_scores"][0] == row["neg_scores"][1]
    (row,) = mine_negatives(retriever, [_query()], groups, splits, k=1)
    assert row["neg_doc_ids"] == ["a"]


def test_a_message_without_group_or_split_is_never_a_negative():
    groups = {d: g for d, g in _doc_groups().items() if d != "a"}
    (row,) = mine_negatives(Bm25Retriever(_store()), [_query()], groups, SPLITS)
    assert row["neg_doc_ids"] == ["b"]


def test_l1_queries_merge_the_replies_of_one_question():
    def pair(pos: str, pos_group: str, query: str = "q?") -> L1Pair:
        return L1Pair("L1", "train", query, "p", "2001", "g1", "t1", pos, "2001", pos_group, "text")

    (q,) = l1_queries([pair("r1", "g1"), pair("r2", "g2")], {"r2": {"n2"}, "p": {"n1"}})
    assert q.query_doc_id == "p" and q.text == "q?"
    assert q.exclude_groups == {"g1", "g2"}
    assert q.exclude_docs == {"p", "r1", "r2", "n1", "n2"}
    with pytest.raises(ValueError, match="disagree"):
        l1_queries([pair("r1", "g1"), pair("r2", "g1", query="other?")])


def test_exported_negatives_survive_the_label_filter(tmp_path):
    """The file goes through `load_precomputed_negatives` and `build_l1_pairs` unchanged."""
    clean, threads = _clean_df(), _threads_df()
    pairs = build_l1_pairs(
        clean,
        threads,
        SPLITS,
        neighbours_df=_neighbours_df(),
        splits=("train",),
        include_requests=True,
        max_negatives=0,
    )
    queries = l1_queries(pairs, NEIGHBOURS, quote_replies(threads))
    assert {"r_short", "nbr2"} <= queries[0].exclude_docs
    assert [q.text for q in queries] == [f"pipeline budget: {QUESTION}"]  # the label build's own text

    path = tmp_path / "negs.jsonl"
    summary = write_negatives(mine_negatives(Bm25Retriever(_store()), queries, _doc_groups(), SPLITS), path)
    assert summary["queries"] == {"train": 1} and summary["negatives"] == 2

    negs = load_precomputed_negatives(path)
    assert negs == {"q1": ("a", "b")}
    (pair,) = build_l1_pairs(
        clean,
        threads,
        SPLITS,
        neighbours_df=_neighbours_df(),
        bm25_negatives=negs,
        splits=("train",),
        max_negatives=2,
    )
    assert pair.neg_doc_ids == ("a", "b")


def test_cli_writes_the_file_the_labels_read(tmp_path, capsys):
    messages = tmp_path / "messages.jsonl"
    write_jsonl(_store().messages.values(), messages)
    clean, threads, nbrs = tmp_path / "clean.parquet", tmp_path / "threads.parquet", tmp_path / "nbrs.parquet"
    _clean_df().to_parquet(clean)
    _threads_df().to_parquet(threads)
    _neighbours_df().to_parquet(nbrs)
    splits = tmp_path / "groups.csv.gz"
    with gzip.open(splits, "wt", encoding="utf-8") as f:
        pd.DataFrame({"group_id": list(SPLITS), "split": list(SPLITS.values())}).to_csv(f, index=False)
    out = tmp_path / "out" / "negs.jsonl"

    assert (
        main(
            [
                "--messages",
                str(messages),
                "--clean",
                str(clean),
                "--threads",
                str(threads),
                "--neighbours",
                str(nbrs),
                "--splits",
                str(splits),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["queries"] == {"train": 1}
    assert load_precomputed_negatives(out) == {"q1": ("a", "b")}


def test_neighbours_of_a_reply_that_is_no_l1_positive_are_excluded_too():
    pairs = build_l1_pairs(_clean_df(), _threads_df(), SPLITS, splits=("train",), max_negatives=0)
    assert [p.pos_doc_id for p in pairs] == ["r1"]  # r_short is too short to be a positive
    assert quote_replies(_threads_df()) == {"q1": {"r1", "r_short"}}

    retriever = Bm25Retriever(_store())
    (without,) = mine_negatives(retriever, l1_queries(pairs, NEIGHBOURS), _doc_groups(), SPLITS)
    assert "nbr2" in without["neg_doc_ids"]  # the case this rule is for
    (row,) = mine_negatives(
        retriever, l1_queries(pairs, NEIGHBOURS, quote_replies(_threads_df())), _doc_groups(), SPLITS
    )
    assert row["neg_doc_ids"] == ["a", "b"]


def test_hybrid_mining_requires_the_guard_list():
    from orgmemory.retrieval import negatives

    with pytest.raises(SystemExit):
        negatives.main(["--retriever", "hybrid"])
