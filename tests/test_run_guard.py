"""Tests for the #10 -> guard runner and DATA.md statistics updater."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from orgmemory.ingest.run_guard import main as guard_main
from orgmemory.ingest.run_guard import run_guard, update_data_md
from orgmemory.labels.eval_items import ItemMeta, ParsedRecord, TrapItem, write_records
from orgmemory.schemas import EvalItem, TimeWindow, Version


def utc(y: int, m: int, d: int, h: int = 10) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def _setup_guard_fixture(tmp_path: Path):
    # Graph of messages across splits:
    # - train: d_tr_keep (clean), d_tr_early (earlier version cited by test changed),
    #          d_tr_thr (same thread as d_tr_early), d_tr_dup (near-dup of d_tr_nbr),
    #          d_tr_nbr (listed as neighbour of d_val_1)
    # - val:   d_val_1
    # - test:  d_test_1, d_test_secret
    threads_df = pd.DataFrame(
        [
            {"doc_id": "d_tr_keep", "thread_id": "th_keep", "group_id": "g_tr_keep"},
            {"doc_id": "d_tr_early", "thread_id": "th_early", "group_id": "g_tr_early"},
            {"doc_id": "d_tr_thr", "thread_id": "th_early", "group_id": "g_tr_early"},
            {"doc_id": "d_tr_nbr", "thread_id": "th_nbr", "group_id": "g_tr_nbr"},
            {"doc_id": "d_tr_dup", "thread_id": "th_dup", "group_id": "g_tr_dup"},
            {"doc_id": "d_val_1", "thread_id": "th_val", "group_id": "g_val"},
            {"doc_id": "d_test_1", "thread_id": "th_test", "group_id": "g_test"},
            {"doc_id": "d_test_secret", "thread_id": "th_sec", "group_id": "g_test"},
        ]
    )
    nbrs_df = pd.DataFrame(
        [
            {"doc_id": "d_tr_keep", "neighbour_ids": []},
            {"doc_id": "d_tr_early", "neighbour_ids": []},
            {"doc_id": "d_tr_thr", "neighbour_ids": []},
            {"doc_id": "d_tr_nbr", "neighbour_ids": []},
            {"doc_id": "d_tr_dup", "neighbour_ids": []},
            {"doc_id": "d_val_1", "neighbour_ids": ["d_tr_nbr"]},
            {"doc_id": "d_test_1", "neighbour_ids": ["d_tr_early"]},
            {"doc_id": "d_test_secret", "neighbour_ids": []},
        ]
    )
    dup_df = pd.DataFrame(
        [
            {"doc_id": "d_tr_keep", "cluster_id": "d_tr_keep", "size": 1},
            {"doc_id": "d_tr_early", "cluster_id": "d_tr_early", "size": 1},
            {"doc_id": "d_tr_thr", "cluster_id": "d_tr_thr", "size": 1},
            {"doc_id": "d_tr_nbr", "cluster_id": "c_dup", "size": 2},
            {"doc_id": "d_tr_dup", "cluster_id": "c_dup", "size": 2},
            {"doc_id": "d_val_1", "cluster_id": "d_val_1", "size": 1},
            {"doc_id": "d_test_1", "cluster_id": "d_test_1", "size": 1},
            {"doc_id": "d_test_secret", "cluster_id": "d_test_secret", "size": 1},
        ]
    )
    splits = {
        "g_tr_keep": "train",
        "g_tr_early": "train",
        "g_tr_nbr": "train",
        "g_tr_dup": "train",
        "g_val": "val",
        "g_test": "test",
    }

    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))
    dev_item = EvalItem(
        "DEV-1", "val", "standard", "What was decided in val?", now_win, "current",
        (Version("d_val_1", utc(2001, 2, 1)),),
    )
    test_item = EvalItem(
        "TEST-1", "test", "changed", "How did the decision change?", now_win, "current",
        (Version("d_tr_early", utc(2001, 1, 1)), Version("d_test_1", utc(2001, 3, 1))),
    )
    trap_item = TrapItem(
        "TRAP-1", "test", "What is secret?", now_win, "current", "trader",
        (Version("d_test_secret", utc(2001, 4, 1)),),
    )

    dev_p = tmp_path / "dev.jsonl"
    test_p = tmp_path / "test.jsonl"
    traps_p = tmp_path / "traps.jsonl"
    write_records([ParsedRecord(dev_item, ItemMeta(group_ids=("g_val",)))], dev_p)
    write_records([ParsedRecord(test_item, ItemMeta(group_ids=("g_test", "g_tr_early")))], test_p)
    write_records([ParsedRecord(trap_item, ItemMeta(group_ids=("g_test",)))], traps_p)

    return dev_p, test_p, traps_p, threads_df, nbrs_df, dup_df, splits


def test_run_guard_excludes_cited_threads_neighbours_and_dups(tmp_path: Path):
    dev_p, test_p, traps_p, threads_df, nbrs_df, dup_df, splits = _setup_guard_fixture(tmp_path)

    removed, summary = run_guard(
        [dev_p, test_p, traps_p],
        threads_df=threads_df,
        nbrs_df=nbrs_df,
        dup_df=dup_df,
        group_splits=splits,
    )
    assert removed == {
        "d_val_1",
        "d_test_1",
        "d_test_secret",
        "d_tr_early",
        "d_tr_thr",
        "d_tr_nbr",
        "d_tr_dup",
    }
    assert "d_tr_keep" not in removed
    assert summary["cited_doc_ids"] == 4
    assert summary["train_docs_total"] == 5
    assert summary["train_docs_removed"] == 4
    assert summary["train_docs_remaining"] == 1
    assert summary["train_groups_removed"] == 3
    assert summary["train_threads_removed"] == 3
    assert summary["leakage_checks_passed"] is True
    assert summary["questions"]["dev"]["total"] == 1
    assert summary["questions"]["test"]["total"] == 1
    assert summary["questions"]["traps"]["total"] == 1


def test_run_guard_rejects_invalid_question_file(tmp_path: Path):
    dev_p, test_p, _, threads_df, nbrs_df, dup_df, splits = _setup_guard_fixture(tmp_path)
    now_win = TimeWindow(utc(2002, 6, 25, 0), utc(2002, 6, 25, 0))
    bad = EvalItem(
        "DEV-BAD", "val", "standard", "Broken train leak?", now_win, "current",
        (Version("d_tr_keep", utc(2001, 1, 1)),),
    )
    write_records([ParsedRecord(bad, ItemMeta(group_ids=("g_tr_keep",)))], dev_p)

    with pytest.raises(ValueError, match="failed validation"):
        run_guard(
            [dev_p, test_p],
            threads_df=threads_df,
            nbrs_df=nbrs_df,
            dup_df=dup_df,
            group_splits=splits,
        )


def test_guard_cli_and_data_md_update(tmp_path: Path):
    dev_p, test_p, traps_p, threads_df, nbrs_df, dup_df, splits = _setup_guard_fixture(tmp_path)

    thr_p = tmp_path / "threads.parquet"
    nbr_p = tmp_path / "neighbours.parquet"
    dup_p = tmp_path / "near_dup_clusters.parquet"
    spl_p = tmp_path / "splits.csv"
    out_ids = tmp_path / "guarded_doc_ids.txt"
    counts_p = tmp_path / "guard_counts.json"
    data_md = tmp_path / "DATA.md"

    threads_df.to_parquet(thr_p, index=False)
    nbrs_df.to_parquet(nbr_p, index=False)
    dup_df.to_parquet(dup_p, index=False)
    pd.DataFrame([{"group_id": k, "split": v} for k, v in splits.items()]).to_csv(spl_p, index=False)
    data_md.write_text("Intro\nThe number removed is recorded here.\nOutro\n", encoding="utf-8")

    rc = guard_main(
        [
            "--dev", str(dev_p),
            "--test", str(test_p),
            "--traps", str(traps_p),
            "--threads", str(thr_p),
            "--neighbours", str(nbr_p),
            "--clusters", str(dup_p),
            "--splits", str(spl_p),
            "--out-ids", str(out_ids),
            "--counts", str(counts_p),
            "--update-data-md",
            "--data-md", str(data_md),
        ]
    )
    assert rc == 0
    assert out_ids.read_text(encoding="utf-8").splitlines() == [
        "d_test_1",
        "d_test_secret",
        "d_tr_dup",
        "d_tr_early",
        "d_tr_nbr",
        "d_tr_thr",
        "d_val_1",
    ]
    loaded = json.loads(counts_p.read_text(encoding="utf-8"))
    assert loaded["train_docs_removed"] == 4

    md_text = data_md.read_text(encoding="utf-8")
    assert "**`4`** of `5` training messages" in md_text
    assert "| traps | 0 | 0 | 0 | 1 | 1 |" in md_text

    # Re-running update_data_md replaces in-place without duplicating the block
    update_data_md(data_md, loaded)
    assert data_md.read_text(encoding="utf-8").count("<!-- guard-stats:start -->") == 1
