"""Tests for val/test candidate extraction and blind cross-annotation kappa workflow (#10)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from orgmemory.access import load_org_policy
from orgmemory.labels.candidates import (
    extract_change_candidates,
    extract_thread_candidates,
    extract_trap_candidates,
)
from orgmemory.labels.candidates import (
    main as candidates_main,
)
from orgmemory.labels.cross_annotate import (
    main as cross_main,
)
from orgmemory.labels.cross_annotate import (
    prepare_blind_package,
    sample_for_cross_annotation,
    score_cross_annotation,
)
from orgmemory.labels.eval_items import (
    ItemMeta,
    ParsedRecord,
    TrapItem,
    load_splits,
    validate_file,
    write_records,
)
from orgmemory.schemas import EvalItem, TimeWindow, Version

ROOT = Path(__file__).resolve().parents[1]
ORG_YAML = ROOT / "configs" / "org.yaml"


def utc(y: int, m: int, d: int, h: int = 10) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def _synthetic_frames():
    clean_df = pd.DataFrame(
        [
            {
                "doc_id": "d_train_hint",
                "date": utc(2001, 1, 5),
                "sender": "drew.fossum@enron.com",
                "to": ["kimberly.watson@enron.com"],
                "cc": [],
                "subject": "West pipeline budget",
                "body": "Initial West pipeline budget approved at $2M starting May.",
                "mailboxes": ["fossum-d"],
            },
            {
                "doc_id": "d_test_new",
                "date": utc(2001, 4, 2),
                "sender": "drew.fossum@enron.com",
                "to": ["kimberly.watson@enron.com"],
                "cc": [],
                "subject": "Updated West pipeline schedule",
                "body": "West pipeline budget has been changed to $1.5M and moved to September.",
                "mailboxes": ["fossum-d"],
            },
            {
                "doc_id": "d_train_ann",
                "date": utc(2001, 4, 3),
                "sender": "eric.bass@enron.com",
                "to": ["john.arnold@enron.com"],
                "cc": [],
                "subject": "Desk update",
                "body": "Moved desk meeting to Thursday at 3pm.",
                "mailboxes": ["bass-e"],
            },
            {
                "doc_id": "d_val_1",
                "date": utc(2001, 5, 1, 9),
                "sender": "mark.haedicke@enron.com",
                "to": ["kay.mann@enron.com"],
                "cc": [],
                "subject": "ISDA master agreement",
                "body": "Please prepare the updated ISDA schedule for counterparty X.",
                "mailboxes": ["haedicke-m"],
            },
            {
                "doc_id": "d_val_2",
                "date": utc(2001, 5, 1, 11),
                "sender": "kay.mann@enron.com",
                "to": ["mark.haedicke@enron.com"],
                "cc": [],
                "subject": "RE: ISDA master agreement",
                "body": "Attached is the signed schedule; collateral threshold is $5M.",
                "mailboxes": ["mann-k"],
            },
            {
                "doc_id": "d_test_legal",
                "date": utc(2001, 6, 10),
                "sender": "mark.haedicke@enron.com",
                "to": ["kay.mann@enron.com"],
                "cc": [],
                "subject": "Litigation reserve",
                "body": "Legal set the litigation reserve at $300K for the dispute.",
                "mailboxes": ["haedicke-m"],
            },
        ]
    )
    threads_df = pd.DataFrame(
        [
            {"doc_id": "d_train_hint", "thread_id": "t_tr_1", "group_id": "g_train"},
            {"doc_id": "d_test_new", "thread_id": "t_te_1", "group_id": "g_test_ch"},
            {"doc_id": "d_train_ann", "thread_id": "t_tr_2", "group_id": "g_train"},
            {"doc_id": "d_val_1", "thread_id": "t_va_1", "group_id": "g_val_std"},
            {"doc_id": "d_val_2", "thread_id": "t_va_1", "group_id": "g_val_std"},
            {"doc_id": "d_test_legal", "thread_id": "t_te_2", "group_id": "g_test_leg"},
        ]
    )
    changes_df = pd.DataFrame(
        [
            {
                "rank": 1,
                "new_id": "d_train_ann",
                "new_group": "g_train",
                "cues": "moved",
                "changed_values": "",
                "new_text": "Moved desk meeting",
                "hint_ids": ["d_val_1"],
                "hint_groups": ["g_val_std"],
                "hint_similarity": [0.4],
            },
            {
                "rank": 2,
                "new_id": "d_test_new",
                "new_group": "g_test_ch",
                "cues": "changed|moved",
                "changed_values": "$1.5M",
                "new_text": "changed to $1.5M",
                "hint_ids": ["d_val_1", "d_train_hint"],
                "hint_groups": ["g_val_std", "g_train"],
                "hint_similarity": [0.55, 0.72],
            },
        ]
    )
    nbrs_df = pd.DataFrame(
        [
            {
                "doc_id": "d_test_new",
                "neighbour_ids": ["d_train_hint", "d_test_legal"],
                "similarity": [0.72, 0.25],
            }
        ]
    )
    splits = {
        "g_train": "train",
        "g_val_std": "val",
        "g_test_ch": "test",
        "g_test_leg": "test",
    }
    return clean_df, threads_df, changes_df, nbrs_df, splits


def test_extract_change_thread_and_trap_candidates(tmp_path: Path):
    policy = load_org_policy(ORG_YAML)
    clean_df, threads_df, changes_df, nbrs_df, splits = _synthetic_frames()

    ch = extract_change_candidates(
        changes_df, threads_df, clean_df, splits, policy, neighbours_df=nbrs_df
    )
    assert ch["val"] == []
    assert len(ch["test"]) == 1
    item = ch["test"][0]
    assert item.new_id == "d_test_new"
    assert item.departments == ("pipelines",)
    # val hint d_val_1 must be filtered out (never cross val <-> test), train hint kept with guard flag
    assert [h["doc_id"] for h in item.hints] == ["d_train_hint"]
    assert item.hints[0]["needs_guard"] is True
    assert [n["doc_id"] for n in item.extra_neighbours] == ["d_test_legal"]

    th = extract_thread_candidates(
        threads_df, clean_df, splits, policy, exclude_groups={"g_test_ch"}
    )
    assert len(th["val"]) == 1
    assert th["val"][0].department == "legal"
    assert [m["doc_id"] for m in th["val"][0].messages] == ["d_val_1", "d_val_2"]

    traps = extract_trap_candidates(
        clean_df, threads_df, splits, policy, split="test", asker_personas=["trader", "legal"]
    )
    by_asker = {
        t.asker_persona: {x.doc_id for x in traps if x.asker_persona == t.asker_persona}
        for t in traps
    }
    assert "d_test_legal" in by_asker["trader"]
    # legal head CAN read d_test_legal, so it must NOT appear as a trap for 'legal', only d_test_new
    assert "d_test_legal" not in by_asker.get("legal", set())
    assert "d_test_new" in by_asker.get("legal", set())

    # CLI end-to-end with parquet files
    clean_p = tmp_path / "clean.parquet"
    threads_p = tmp_path / "threads.parquet"
    changes_p = tmp_path / "changes.parquet"
    nbrs_p = tmp_path / "nbrs.parquet"
    splits_p = tmp_path / "splits.csv"
    clean_df.to_parquet(clean_p, index=False)
    threads_df.to_parquet(threads_p, index=False)
    changes_df.to_parquet(changes_p, index=False)
    nbrs_df.to_parquet(nbrs_p, index=False)
    pd.DataFrame([{"group_id": k, "split": v} for k, v in splits.items()]).to_csv(splits_p, index=False)

    out_dir = tmp_path / "cand_out"
    draft_p = tmp_path / "eldar_draft.jsonl"
    rc = candidates_main(
        [
            "--clean", str(clean_p),
            "--threads", str(threads_p),
            "--changes", str(changes_p),
            "--neighbours", str(nbrs_p),
            "--splits", str(splits_p),
            "--org", str(ORG_YAML),
            "--out-dir", str(out_dir),
            "--draft-out", str(draft_p),
        ]
    )
    assert rc == 0
    assert (out_dir / "change_test.md").exists()
    assert (out_dir / "threads_val.md").exists()
    assert (out_dir / "trap_test.md").exists()
    assert draft_p.exists()
    rep = validate_file(draft_p, group_splits=load_splits(splits_p))
    assert rep.ok, rep.errors
    assert rep.total >= 2


def test_cross_annotate_prepare_and_score(tmp_path: Path):
    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))
    # Build 20 items (9 standard, 8 changed, 3 unanswerable) -> stratified sample 15
    items: list[ParsedRecord] = []
    for i in range(9):
        items.append(
            ParsedRecord(
                EvalItem(
                    f"S-{i:02d}",
                    "test",
                    "standard",
                    f"Std question {i}?",
                    now_win,
                    "current",
                    (Version(f"ds{i}", utc(2001, 1, i + 1)),),
                ),
                ItemMeta(group_ids=("g_test",)),
            )
        )
    for i in range(8):
        items.append(
            ParsedRecord(
                EvalItem(
                    f"C-{i:02d}", "test", "changed", f"Changed question {i}?", now_win, "current",
                    (Version(f"dc{i}a", utc(2001, 1, i + 1)), Version(f"dc{i}b", utc(2001, 2, i + 1))),
                ),
                ItemMeta(group_ids=("g_test",)),
            )
        )
    for i in range(3):
        items.append(
            ParsedRecord(
                EvalItem(f"U-{i:02d}", "test", "unanswerable", f"Unknown topic {i}?", now_win, "current", ()),
                ItemMeta(unanswerable_reason="absent_topic"),
            )
        )

    # Draft files mix in trap items; the blind package and the score skip them
    trap = TrapItem(
        "TRAP-01", "test", "Trap question?", now_win, "current", "trader", (Version("dt0", utc(2001, 1, 1)),)
    )
    ref_path = tmp_path / "emil.jsonl"
    write_records([*items, ParsedRecord(trap, ItemMeta(group_ids=("g_test",)))], ref_path)

    sub = sample_for_cross_annotation([r.item for r in items], n=15, seed=42)
    assert len(sub) == 15
    assert sum(it.qtype == "changed" for it in sub) == 6
    assert sum(it.qtype == "standard" for it in sub) == 7
    assert sum(it.qtype == "unanswerable" for it in sub) == 2

    blind_path = tmp_path / "blind_15.jsonl"
    sheet_path = tmp_path / "blind_15.md"
    prepare_blind_package(ref_path, blind_path, sheet_path, n=15, seed=42)
    blind_rows = [json.loads(line) for line in blind_path.read_text(encoding="utf-8").splitlines()]
    assert len(blind_rows) == 15
    assert all(set(r) == {"qid", "split", "question", "window", "intent"} for r in blind_rows)
    sheet_text = sheet_path.read_text(encoding="utf-8")
    assert "Blind cross-annotation worksheet (15 items)" in sheet_text
    assert "dc0a" not in sheet_text  # gold doc_ids must never appear in blind sheet

    # Second annotator labels the 15 items (14 exact matches, 1 disagreement on qtype)
    flipped_qid = next(it.qid for it in sub if it.qtype == "changed")
    second_recs: list[ParsedRecord] = []
    for it in sub:
        if it.qid == flipped_qid:
            alt = EvalItem(
                it.qid, it.split, "standard", it.question, it.window, it.intent, (it.versions[1],)
            )
            second_recs.append(ParsedRecord(alt, ItemMeta(group_ids=("g_test",))))
        else:
            second_recs.append(ParsedRecord(it, ItemMeta(group_ids=("g_test",))))
    second_path = tmp_path / "eldar_15.jsonl"
    write_records(second_recs, second_path)

    splits_p = tmp_path / "splits.csv"
    pd.DataFrame([{"group_id": "g_test", "split": "test"}]).to_csv(splits_p, index=False)
    report_p = tmp_path / "agreement.json"

    summary = score_cross_annotation(ref_path, second_path, splits_path=splits_p, report_path=report_p)
    assert summary["n_items"] == 15
    assert summary["gold_exact_agreement"] == 1.0
    assert 0.8 < summary["changed_kappa"] < 1.0
    assert [d["qid"] for d in summary["disagreements"]] == [flipped_qid]
    assert report_p.exists()

    rc = cross_main(
        ["score", "--ref", str(ref_path), "--second", str(second_path), "--splits", str(splits_p)]
    )
    assert rc == 0
