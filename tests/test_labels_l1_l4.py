"""Unit tests for L1-L4 label generation, BM25/temporal negatives, and split-guard enforcement (#11)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from orgmemory.labels.build_labels import (
    LabelLeakageError,
    assert_no_label_leakage,
    build_all_labels,
)
from orgmemory.labels.build_labels import (
    main as labels_main,
)
from orgmemory.labels.qa_pairs import L1Pair, build_l1_pairs
from orgmemory.labels.qmsum import extract_qmsum_pairs
from orgmemory.labels.subject_body import build_l2_pairs
from orgmemory.labels.temporal import build_l4_triples, format_time_tag


def utc(y: int, m: int, d: int, h: int = 10) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def _synthetic_enron():
    clean_df = pd.DataFrame(
        [
            # Group g_tr1: stale msg -> question -> quote reply -> future msg
            {
                "doc_id": "d_stale",
                "date": utc(2001, 1, 1),
                "sender": "alice@enron.com",
                "to": ["bob@enron.com"],
                "cc": [],
                "subject": "West pipeline terms",
                "body": (
                    "Initial West pipeline draft specified a $2M cap for contractor fees and "
                    "engineering services in Q1."
                ),
            },
            {
                "doc_id": "d_q1",
                "date": utc(2001, 2, 1),
                "sender": "alice@enron.com",
                "to": ["bob@enron.com"],
                "cc": [],
                "subject": "West pipeline terms",
                "body": "What is the final budget approved for West pipeline phase one?",
            },
            {
                "doc_id": "d_pos1",
                "date": utc(2001, 2, 3),
                "sender": "bob@enron.com",
                "to": ["alice@enron.com"],
                "cc": [],
                "subject": "RE: West pipeline terms",
                "body": "The board approved $1.5M for West pipeline phase one starting in May.",
            },
            {
                "doc_id": "d_short_reply",
                "date": utc(2001, 2, 4),
                "sender": "bob@enron.com",
                "to": ["alice@enron.com"],
                "cc": [],
                "subject": "RE: West pipeline terms",
                "body": "Thanks, sounds good.",  # < 10 tokens -> skipped
            },
            {
                "doc_id": "d_subj_only",
                "date": utc(2001, 2, 5),
                "sender": "bob@enron.com",
                "to": ["alice@enron.com"],
                "cc": [],
                "subject": "RE: West pipeline terms",
                "body": "Subject-linked reply with enough tokens to otherwise pass length filtering.",
            },
            {
                "doc_id": "d_future",
                "date": utc(2001, 3, 15),
                "sender": "alice@enron.com",
                "to": ["bob@enron.com"],
                "cc": [],
                "subject": "West pipeline terms",
                "body": (
                    "Follow-up confirmation that phase one construction work officially begins "
                    "in Houston in late May."
                ),
            },
            # Group g_tr2: other train group (valid negative + L2 candidate)
            {
                "doc_id": "d_other1",
                "date": utc(2001, 2, 10),
                "sender": "carol@enron.com",
                "to": ["dan@enron.com"],
                "cc": [],
                "subject": "Litigation reserve review",
                "body": (
                    "Legal confirmed the litigation reserve remains at $300K for the second quarter "
                    "pending outside counsel review."
                ),
            },
            {
                "doc_id": "d_other_generic",
                "date": utc(2001, 2, 11),
                "sender": "carol@enron.com",
                "to": ["dan@enron.com"],
                "cc": [],
                "subject": "lunch",
                "body": (
                    "Are we still meeting in the downstairs cafe at noon today with the trading team?"
                ),
            },
            # Group g_tr_nbr: content neighbour of d_q1 -> must NOT be used as negative for d_q1
            {
                "doc_id": "d_nbr",
                "date": utc(2001, 2, 12),
                "sender": "eve@enron.com",
                "to": ["frank@enron.com"],
                "cc": [],
                "subject": "West pipeline neighbour",
                "body": (
                    "Related West pipeline discussion from another desk with very similar wording "
                    "and details."
                ),
            },
            # Group g_tr_dup: near-duplicate of d_pos1 -> must NOT be negative for d_q1
            {
                "doc_id": "d_dup",
                "date": utc(2001, 2, 13),
                "sender": "eve@enron.com",
                "to": ["frank@enron.com"],
                "cc": [],
                "subject": "West pipeline copy",
                "body": "The board approved $1.5M for West pipeline phase one starting in May.",
            },
            # Group g_tr_guard: guarded train doc -> must NEVER appear anywhere
            {
                "doc_id": "d_guarded",
                "date": utc(2001, 2, 14),
                "sender": "bob@enron.com",
                "to": ["alice@enron.com"],
                "cc": [],
                "subject": "Guarded topic",
                "body": "Can you share the guarded memorandum before tomorrow morning please?",
            },
            # Group g_test: test split -> must NEVER enter train labels
            {
                "doc_id": "d_test_q",
                "date": utc(2001, 4, 1),
                "sender": "zoe@enron.com",
                "to": ["ian@enron.com"],
                "cc": [],
                "subject": "Test question",
                "body": "What is the test deadline for submitting the quarterly filing?",
            },
            {
                "doc_id": "d_test_a",
                "date": utc(2001, 4, 2),
                "sender": "ian@enron.com",
                "to": ["zoe@enron.com"],
                "cc": [],
                "subject": "RE: Test question",
                "body": "The quarterly filing deadline was set to April 15 by corporate accounting.",
            },
        ]
    )

    rows = [
        ("d_stale", None, None, "t1", "g_tr1"),
        ("d_q1", None, None, "t1", "g_tr1"),
        ("d_pos1", "d_q1", "quote", "t1", "g_tr1"),
        ("d_short_reply", "d_q1", "quote", "t1", "g_tr1"),
        ("d_subj_only", "d_q1", "subject", "t1", "g_tr1"),
        ("d_future", None, None, "t1", "g_tr1"),
        ("d_other1", None, None, "t2", "g_tr2"),
        ("d_other_generic", None, None, "t3", "g_tr2"),
        ("d_nbr", None, None, "t4", "g_tr_nbr"),
        ("d_dup", None, None, "t5", "g_tr_dup"),
        ("d_guarded", None, None, "t6", "g_tr_guard"),
        ("d_test_q", None, None, "t7", "g_test"),
        ("d_test_a", "d_test_q", "quote", "t7", "g_test"),
    ]
    threads_df = pd.DataFrame(
        rows, columns=["doc_id", "parent_id", "link_rule", "thread_id", "group_id"]
    )

    nbrs_df = pd.DataFrame([{"doc_id": "d_q1", "neighbour_ids": ["d_nbr"]}])
    dup_df = pd.DataFrame(
        [
            {"doc_id": "d_pos1", "cluster_id": "c_pos", "size": 2},
            {"doc_id": "d_dup", "cluster_id": "c_pos", "size": 2},
        ]
    )
    splits = {
        "g_tr1": "train",
        "g_tr2": "train",
        "g_tr_nbr": "train",
        "g_tr_dup": "train",
        "g_tr_guard": "train",
        "g_test": "test",
    }
    return clean_df, threads_df, nbrs_df, dup_df, splits


def test_l1_uses_quote_only_and_filters_bm25_negatives():
    clean_df, threads_df, nbrs_df, dup_df, splits = _synthetic_enron()
    # Provide #5 BM25 negatives including illegal ones (same-group, neighbour, dup, guarded, test)
    bm25_negs = {
        "d_q1": ["d_stale", "d_nbr", "d_dup", "d_guarded", "d_test_a", "d_other1", "d_other_generic"]
    }
    l1 = build_l1_pairs(
        clean_df,
        threads_df,
        splits,
        guarded_doc_ids={"d_guarded"},
        neighbours_df=nbrs_df,
        dup_df=dup_df,
        bm25_negatives=bm25_negs,
    )
    assert len(l1) == 1
    pair = l1[0]
    assert pair.query_doc_id == "d_q1"
    assert pair.pos_doc_id == "d_pos1"
    assert "What is the final budget approved" in pair.query
    # Only clean other-group train docs remain as negatives
    assert set(pair.neg_doc_ids) == {"d_other1", "d_other_generic"}


def test_l2_skips_generic_subjects_and_respects_cap():
    clean_df, threads_df, _, _, splits = _synthetic_enron()
    l2 = build_l2_pairs(
        clean_df,
        threads_df,
        splits,
        guarded_doc_ids={"d_guarded"},
        max_per_split={"train": 2},
        seed=42,
    )
    assert len(l2) == 2
    assert all(p.query != "lunch" for p in l2)
    assert all(p.pos_doc_id not in {"d_guarded", "d_test_q", "d_test_a"} for p in l2)


def test_l3_qmsum_chunks_and_splits():
    meetings = [
        {
            "meeting_id": "m1",
            "meeting_transcripts": [
                {"speaker": "PM", "content": " ".join(["alpha"] * 140)},
                {"speaker": "UX", "content": " ".join(["beta"] * 140)},
                {"speaker": "Eng", "content": " ".join(["gamma"] * 140)},
            ],
            "specific_query_list": [
                {"query": "What did PM say?", "relevant_text_span": [["0", "0"]]}
            ],
        }
    ]
    pairs = extract_qmsum_pairs(meetings, split="train", max_tokens=160, stride=20)
    assert len(pairs) >= 1
    assert pairs[0].split == "train"
    assert "alpha" in pairs[0].pos_text
    assert all("alpha" not in txt for txt in pairs[0].neg_texts)

    with pytest.raises(ValueError, match="official 'train' or 'val'"):
        extract_qmsum_pairs(meetings, split="test")


def test_l4_time_tags_and_temporal_triples():
    assert (
        format_time_tag(utc(2000, 3, 1, 0), utc(2000, 5, 31, 0), utc(2000, 6, 15, 0))
        == "[ref: 01 Mar–31 May 2000] [doc: 15 Jun 2000, after ref, 1–4 weeks]"
    )
    assert "before ref, 3–12 months" in format_time_tag(
        utc(2001, 6, 1), utc(2001, 6, 8), utc(2001, 1, 1)
    )
    assert "inside ref, ≤1 week" in format_time_tag(
        utc(2001, 2, 1), utc(2001, 2, 8), utc(2001, 2, 3)
    )

    clean_df, threads_df, nbrs_df, dup_df, splits = _synthetic_enron()
    l1 = build_l1_pairs(
        clean_df, threads_df, splits, guarded_doc_ids={"d_guarded"}, neighbours_df=nbrs_df, dup_df=dup_df
    )
    l4 = build_l4_triples(l1, clean_df, threads_df, splits, guarded_doc_ids={"d_guarded"})
    assert len(l4) == 1
    tr = l4[0]
    assert tr.pos_doc_id == "d_pos1"
    kinds = {n.doc_id: n.kind for n in tr.negatives}
    assert kinds["d_stale"] == "stale"
    assert kinds["d_future"] == "future"
    assert "other_group" in kinds.values()


def test_assert_no_label_leakage_catches_guarded_or_test_leak():
    clean_df, threads_df, _, _, splits = _synthetic_enron()
    doc_to_group = threads_df.set_index("doc_id")["group_id"].to_dict()
    bad_l1 = [
        L1Pair(
            "L1-1", "train", "q", "d_q1", "2001-02-01", "g_tr1", "t1",
            "d_test_a", "2001-04-02", "g_test", "reply", ("d_other1",),
        )
    ]
    with pytest.raises(LabelLeakageError):
        assert_no_label_leakage(
            bad_l1, [], [], doc_to_group=doc_to_group, group_splits=splits,
            guarded_doc_ids=set(), expected_split="train",
        )


def test_build_all_labels_cli_end_to_end(tmp_path: Path):
    clean_df, threads_df, nbrs_df, dup_df, splits = _synthetic_enron()
    clean_p = tmp_path / "clean.parquet"
    thr_p = tmp_path / "threads.parquet"
    nbr_p = tmp_path / "neighbours.parquet"
    dup_p = tmp_path / "clusters.parquet"
    spl_p = tmp_path / "splits.csv"
    guard_p = tmp_path / "guarded.txt"
    qmsum_dir = tmp_path / "qmsum"
    out_dir = tmp_path / "labels"
    hc_p = tmp_path / "hc.md"
    cnt_p = tmp_path / "label_counts.json"

    clean_df.to_parquet(clean_p, index=False)
    threads_df.to_parquet(thr_p, index=False)
    nbrs_df.to_parquet(nbr_p, index=False)
    dup_df.to_parquet(dup_p, index=False)
    pd.DataFrame([{"group_id": k, "split": v} for k, v in splits.items()]).to_csv(spl_p, index=False)
    guard_p.write_text("d_guarded\n", encoding="utf-8")

    qmsum_dir.mkdir()
    (qmsum_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "meeting_id": "qm1",
                "meeting_transcripts": [
                    {"speaker": "A", "content": " ".join(["topic"] * 140)},
                    {"speaker": "B", "content": " ".join(["other"] * 140)},
                ],
                "specific_query_list": [{"query": "What topic?", "relevant_text_span": [[0, 0]]}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rc = labels_main(
        [
            "--clean", str(clean_p),
            "--threads", str(thr_p),
            "--neighbours", str(nbr_p),
            "--clusters", str(dup_p),
            "--splits", str(spl_p),
            "--guarded", str(guard_p),
            "--qmsum-dir", str(qmsum_dir),
            "--out-dir", str(out_dir),
            "--handcheck", str(hc_p),
            "--counts", str(cnt_p),
        ]
    )
    assert rc == 0
    stats = json.loads(cnt_p.read_text(encoding="utf-8"))
    assert stats["L1"]["train"] == 1
    assert stats["L2"]["train"] == 1  # capped to |L1|
    assert stats["L3_qmsum"]["train"] >= 1
    assert stats["L4"]["train"] == 1
    assert stats["leakage_checks_passed"] is True
    assert (out_dir / "l1_train.jsonl").exists()
    assert (out_dir / "l3_train.jsonl").exists()
    assert (out_dir / "l4_train.jsonl").exists()
    assert hc_p.exists()

    # Also verify build_all_labels directly without QMSum present
    res2 = build_all_labels(
        clean_df=clean_df,
        threads_df=threads_df,
        group_splits=splits,
        guarded_doc_ids={"d_guarded"},
        out_dir=tmp_path / "labels2",
        handcheck_path=None,
        counts_path=None,
    )
    assert res2["L3_qmsum"]["available"] is False
