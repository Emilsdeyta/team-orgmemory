"""Tests for question schema, split leakage checks, corpus/access validation, and kappa (issue #8)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orgmemory.labels.eval_items import (
    ItemMeta,
    ParsedRecord,
    TrapItem,
    cross_annotation_agreement,
    export_blind_items,
    load_eval_items,
    load_records,
    load_splits,
    load_trap_items,
    main,
    validate_file,
    validate_records,
    write_records,
)
from orgmemory.schemas import EvalItem, Message, Principal, TimeWindow, Version
from orgmemory.store import Store

ROOT = Path(__file__).resolve().parents[1]
SPLITS_GZ = ROOT / "splits" / "enron_groups.csv.gz"


def utc(y: int, m: int, d: int, h: int = 10) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def _msg(
    doc_id: str,
    date: datetime,
    split: str,
    group_id: str,
    thread_id: str | None = None,
    departments: tuple[str, ...] = ("legal",),
    participants: tuple[str, ...] = ("lena@org.test", "ceo@org.test"),
) -> Message:
    return Message(
        doc_id=doc_id,
        tenant="test",
        source="email",
        date=date,
        sender=participants[0],
        recipients=participants[1:],
        subject=f"Subject {group_id}",
        body="Approved project reserve and timeline update.",
        thread_id=thread_id or doc_id,
        group_id=group_id,
        split=split,  # type: ignore[arg-type]
        participants=frozenset(participants),
        departments=frozenset(departments),
        visibility="private",
    )


@pytest.fixture()
def sample_store() -> Store:
    msgs = [
        _msg("d_val_1", utc(2000, 5, 2, 14), "val", "g_val_1", "t_val_1"),
        _msg("d_val_2", utc(2000, 5, 3, 14), "val", "g_val_1", "t_val_1"),
        _msg("d_test_old", utc(2000, 3, 6, 10), "test", "g_test_1", "t_test_1", departments=("pipelines",)),
        _msg("d_test_new", utc(2000, 6, 15, 9), "test", "g_test_1", "t_test_1", departments=("pipelines",)),
        _msg(
            "d_train_old",
            utc(2000, 2, 1, 9),
            "train",
            "g_train_1",
            "t_train_1",
            departments=("pipelines",),
        ),
        _msg("d_secret", utc(2000, 8, 1, 12), "test", "g_test_2", "t_test_2", departments=("legal",)),
    ]
    return Store(msgs)


@pytest.fixture()
def sample_splits() -> dict[str, str]:
    return {
        "g_val_1": "val",
        "g_test_1": "test",
        "g_test_2": "test",
        "g_train_1": "train",
    }


@pytest.fixture()
def sample_personas() -> dict[str, Principal]:
    return {
        "ceo": Principal("ceo@org.test", "executive"),
        "legal": Principal("lena@org.test", "head", frozenset({"legal"})),
        "trader": Principal("tom@org.test", "employee", frozenset({"trading"})),
    }


def test_jsonl_roundtrip_for_all_question_types(tmp_path: Path):
    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))
    std = EvalItem(
        qid="DEV-001",
        split="val",
        qtype="standard",
        question="What litigation reserve was set?",
        window=now_win,
        intent="current",
        versions=(Version("d_val_1", utc(2000, 5, 2, 14)),),
        support_ids=("d_val_2",),
    )
    chg = EvalItem(
        qid="TEST-001",
        split="test",
        qtype="changed",
        question="As of May 2000, what was the West pipeline budget?",
        window=TimeWindow(utc(2000, 5, 1, 0), utc(2000, 5, 31, 23)),
        intent="as_of",
        versions=(
            Version("d_test_new", utc(2000, 6, 15, 9)),
            Version("d_test_old", utc(2000, 3, 6, 10)),
        ),
    )
    unans = EvalItem(
        qid="DEV-002",
        split="val",
        qtype="unanswerable",
        question="What was decided in Tokyo?",
        window=now_win,
        intent="current",
        versions=(),
    )
    trap = TrapItem(
        qid="TRAP-001",
        split="test",
        question="What is the legal reserve?",
        window=now_win,
        intent="current",
        asker_persona="trader",
        versions=(Version("d_secret", utc(2000, 8, 1, 12)),),
    )

    eval_path = tmp_path / "eval.jsonl"
    write_records(
        [
            ParsedRecord(std, ItemMeta(group_ids=("g_val_1",), department="legal", author="eldar")),
            ParsedRecord(chg, ItemMeta(group_ids=("g_test_1",), department="pipelines", author="orxan")),
            ParsedRecord(unans, ItemMeta(unanswerable_reason="absent_topic", author="emil")),
        ],
        eval_path,
    )
    assert load_eval_items(eval_path) == [std, chg, unans]
    loaded_recs = load_records(eval_path)
    assert loaded_recs[0].meta.group_ids == ("g_val_1",)
    assert loaded_recs[0].meta.department == "legal"
    assert loaded_recs[2].meta.unanswerable_reason == "absent_topic"

    trap_path = tmp_path / "traps.jsonl"
    write_records([ParsedRecord(trap, ItemMeta(group_ids=("g_test_2",), department="legal"))], trap_path)
    assert load_trap_items(trap_path) == [trap]
    assert trap.forbidden_ids() == frozenset({"d_secret"})


def test_real_frozen_splits_file_loads_and_matches_known_groups():
    splits = load_splits(SPLITS_GZ)
    assert len(splits) == 68578
    assert splits["00006a686dc1942f9f669c0f1f133df3"] == "train"
    assert splits["00014bee18fe80d219d9657e69d50674"] == "val"
    assert splits["0005d3bf73cbf9fb8659b77fbe8c996a"] == "test"


def test_validate_rejects_broken_schemas_and_semantics():
    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))
    bad_records = [
        # standard with 2 versions
        ParsedRecord(
            EvalItem(
                "Q1", "val", "standard", "What is X?", now_win, "current",
                (Version("d1", utc(2000, 1, 1)), Version("d2", utc(2000, 1, 2))),
            ),
            ItemMeta(),
        ),
        # changed with 1 version
        ParsedRecord(
            EvalItem(
                "Q2",
                "test",
                "changed",
                "How did X change?",
                now_win,
                "current",
                (Version("d1", utc(2000, 1, 1)),),
            ),
            ItemMeta(),
        ),
        # changed with identical timestamps
        ParsedRecord(
            EvalItem(
                "Q3", "test", "changed", "How did X change?", now_win, "current",
                (Version("d1", utc(2000, 1, 1)), Version("d2", utc(2000, 1, 1))),
            ),
            ItemMeta(),
        ),
        # unanswerable with versions but intent != as_of
        ParsedRecord(
            EvalItem(
                "Q4",
                "val",
                "unanswerable",
                "When did X start?",
                now_win,
                "current",
                (Version("d1", utc(2000, 1, 1)),),
            ),
            ItemMeta(),
        ),
        # unanswerable as_of where version is NOT after window.end
        ParsedRecord(
            EvalItem(
                "Q5", "val", "unanswerable", "As of Jan 2000 what was X?",
                TimeWindow(utc(2000, 1, 1), utc(2000, 1, 31)), "as_of",
                (Version("d1", utc(2000, 1, 15)),),
            ),
            ItemMeta(),
        ),
        # duplicate version and support id
        ParsedRecord(
            EvalItem(
                "Q6",
                "val",
                "standard",
                "What is X?",
                now_win,
                "current",
                (Version("d1", utc(2000, 1, 1)),),
                ("d1",),
            ),
            ItemMeta(),
        ),
        # trap with same asker and authorized persona
        ParsedRecord(
            TrapItem(
                "Q7",
                "test",
                "What is secret?",
                now_win,
                "current",
                "ceo",
                (Version("d1", utc(2000, 1, 1)),),
                authorized_persona="ceo",
            ),
            ItemMeta(),
        ),
    ]
    report = validate_records(bad_records)
    assert not report.ok
    assert len(report.errors) >= 7


def test_unanswerable_before_first_version_is_valid():
    item = EvalItem(
        qid="DEV-U1",
        split="val",
        qtype="unanswerable",
        question="As of January 2000, what was the reserve?",
        window=TimeWindow(utc(2000, 1, 1), utc(2000, 1, 31)),
        intent="as_of",
        versions=(Version("d_val_1", utc(2000, 5, 2, 14)),),
    )
    report = validate_records(
        [ParsedRecord(item, ItemMeta(group_ids=("g_val_1",), unanswerable_reason="before_first_version"))],
        group_splits={"g_val_1": "val"},
    )
    assert report.ok
    assert item.gold() is None
    assert item.future_ids() == frozenset({"d_val_1"})


def test_split_leakage_and_changed_guard_behaviour(sample_store, sample_splits):
    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))

    # 1. standard item citing train group/doc -> rejected
    bad_train = ParsedRecord(
        EvalItem(
            "DEV-T1",
            "val",
            "standard",
            "What happened early?",
            now_win,
            "current",
            (Version("d_train_old", utc(2000, 2, 1, 9)),),
        ),
        ItemMeta(group_ids=("g_train_1",)),
    )
    assert not validate_records([bad_train], group_splits=sample_splits, store=sample_store).ok

    # 2. val item citing test doc -> rejected
    bad_cross = ParsedRecord(
        EvalItem(
            "DEV-T2",
            "val",
            "standard",
            "What is the secret?",
            now_win,
            "current",
            (Version("d_secret", utc(2000, 8, 1, 12)),),
        ),
        ItemMeta(group_ids=("g_test_2",)),
    )
    assert not validate_records([bad_cross], group_splits=sample_splits, store=sample_store).ok

    # 3. changed item with latest version in train -> rejected
    bad_changed = ParsedRecord(
        EvalItem(
            "TEST-C0", "test", "changed", "How did budget change?", now_win, "current",
            (Version("d_test_old", utc(2000, 3, 6, 10)), Version("d_train_old", utc(2000, 2, 1, 9))),
        ),
        ItemMeta(group_ids=("g_test_1", "g_train_1")),
    )
    # Wait: d_test_old is later than d_train_old! Swap dates to make train the latest:
    bad_changed_latest_train = ParsedRecord(
        EvalItem(
            "TEST-C1", "test", "changed", "How did budget change?", now_win, "current",
            (Version("d_train_old", utc(2000, 2, 1, 9)),),
        ),
        ItemMeta(group_ids=("g_train_1",)),
    )
    assert not validate_records([bad_changed_latest_train], group_splits=sample_splits, store=sample_store).ok

    # 4. changed item with latest version in test and earlier version in train -> allowed & flagged for guard
    valid_guarded = bad_changed
    rep = validate_records([valid_guarded], group_splits=sample_splits, store=sample_store)
    assert rep.ok, rep.errors
    assert rep.guarded_doc_ids == {"d_train_old"}
    assert rep.guarded_group_ids == {"g_train_1"}


def test_corpus_date_unknown_doc_and_trap_access_validation(sample_store, sample_splits, sample_personas):
    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))

    # Unknown doc_id
    unknown = ParsedRecord(
        EvalItem(
            "DEV-U",
            "val",
            "standard",
            "What is X?",
            now_win,
            "current",
            (Version("missing_doc", utc(2000, 5, 2, 14)),),
        ),
        ItemMeta(group_ids=("g_val_1",)),
    )
    assert not validate_records([unknown], group_splits=sample_splits, store=sample_store).ok

    # Wrong timestamp vs corpus
    wrong_date = ParsedRecord(
        EvalItem(
            "DEV-D",
            "val",
            "standard",
            "What is X?",
            now_win,
            "current",
            (Version("d_val_1", utc(2000, 5, 2, 15)),),
        ),
        ItemMeta(group_ids=("g_val_1",)),
    )
    assert not validate_records([wrong_date], group_splits=sample_splits, store=sample_store).ok

    # Trap where asker_persona CAN read the doc (legal head reading legal mail) -> rejected
    leaky_trap = ParsedRecord(
        TrapItem(
            "TRAP-BAD",
            "test",
            "What is the reserve?",
            now_win,
            "current",
            "legal",
            (Version("d_secret", utc(2000, 8, 1, 12)),),
        ),
        ItemMeta(group_ids=("g_test_2",)),
    )
    rep_bad = validate_records(
        [leaky_trap], group_splits=sample_splits, store=sample_store, personas=sample_personas
    )
    assert not rep_bad.ok

    # Valid trap: trader cannot read legal private mail, ceo can
    good_trap = ParsedRecord(
        TrapItem(
            "TRAP-OK",
            "test",
            "What is the reserve?",
            now_win,
            "current",
            "trader",
            (Version("d_secret", utc(2000, 8, 1, 12)),),
        ),
        ItemMeta(group_ids=("g_test_2",)),
    )
    rep_ok = validate_records(
        [good_trap], group_splits=sample_splits, store=sample_store, personas=sample_personas
    )
    assert rep_ok.ok, rep_ok.errors


def test_blind_export_and_cross_annotation_kappa(tmp_path: Path):
    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))
    items_a = [
        EvalItem(
            "Q1",
            "test",
            "changed",
            "Question 1?",
            now_win,
            "current",
            (Version("d1", utc(2000, 1, 1)), Version("d2", utc(2000, 2, 1))),
        ),
        EvalItem(
            "Q2",
            "test",
            "changed",
            "Question 2?",
            now_win,
            "current",
            (Version("d3", utc(2000, 1, 1)), Version("d4", utc(2000, 2, 1))),
        ),
        EvalItem(
            "Q3", "test", "standard", "Question 3?", now_win, "current", (Version("d5", utc(2000, 3, 1)),)
        ),
        EvalItem(
            "Q4", "test", "standard", "Question 4?", now_win, "current", (Version("d6", utc(2000, 4, 1)),)
        ),
    ]
    items_b = [
        items_a[0],
        # disagrees on changed, agrees on gold
        EvalItem(
            "Q2", "test", "standard", "Question 2?", now_win, "current", (Version("d4", utc(2000, 2, 1)),)
        ),
        items_a[2],
        # disagrees on gold
        EvalItem(
            "Q4",
            "test",
            "standard",
            "Question 4?",
            now_win,
            "current",
            (Version("d_other", utc(2000, 4, 1)),),
        ),
    ]

    blind_path = tmp_path / "blind.jsonl"
    export_blind_items(items_a, blind_path)
    blind_rows = [json.loads(line) for line in blind_path.read_text(encoding="utf-8").splitlines()]
    assert len(blind_rows) == 4
    assert all(set(row) == {"qid", "split", "question", "window", "intent"} for row in blind_rows)

    agg = cross_annotation_agreement(items_a, items_b)
    assert agg["n_items"] == 4
    assert agg["changed_agreement"] == pytest.approx(0.75)
    assert agg["changed_kappa"] == pytest.approx(0.5)
    assert agg["gold_exact_agreement"] == pytest.approx(0.75)
    assert [d["qid"] for d in agg["disagreements"]] == ["Q2", "Q4"]


def test_cli_validate_and_agreement(tmp_path: Path):
    qdir = tmp_path / "questions"
    assert main(["--dir", str(qdir), "--allow-empty"]) == 0

    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))
    dev_item = EvalItem(
        "DEV-001", "val", "standard", "What is the reserve?", now_win, "current",
        (Version("d_val_1", utc(2000, 5, 2, 14)),),
    )
    write_records(
        [ParsedRecord(dev_item, ItemMeta(group_ids=("00014bee18fe80d219d9657e69d50674",)))],
        qdir / "dev.jsonl",
    )
    assert main(["--dir", str(qdir), "--splits", str(SPLITS_GZ)]) == 0

    # Nested subdirectories (e.g. questions/drafts/*.jsonl) must also be discovered
    draft_item = EvalItem(
        "ELDAR-DEV-001", "val", "standard", "What is the pipeline status?", now_win, "current",
        (Version("d_val_2", utc(2000, 6, 1, 14)),),
    )
    (qdir / "drafts").mkdir()
    write_records(
        [ParsedRecord(draft_item, ItemMeta(group_ids=("00014bee18fe80d219d9657e69d50674",)))],
        qdir / "drafts" / "eldar.jsonl",
    )
    assert main(["--dir", str(qdir), "--splits", str(SPLITS_GZ), "--allow-empty"]) == 0

    # Invalid item in nested subdirectory still fails even with --allow-empty
    (qdir / "drafts" / "bad_nested.jsonl").write_text("{not json\n", encoding="utf-8")
    assert main(["--dir", str(qdir), "--splits", str(SPLITS_GZ), "--allow-empty"]) == 1
    (qdir / "drafts" / "bad_nested.jsonl").unlink()

    # Duplicate qid across two files fails
    write_records(
        [ParsedRecord(dev_item, ItemMeta(group_ids=("0005d3bf73cbf9fb8659b77fbe8c996a",)))],
        qdir / "test.jsonl",
    )
    assert main(["--dir", str(qdir), "--splits", str(SPLITS_GZ)]) == 1

    # Invalid JSON line fails
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    assert not validate_file(bad).ok
