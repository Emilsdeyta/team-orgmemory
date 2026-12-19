"""Tests for #20 error analysis, anonymization, faithfulness kappa, and report generation."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orgmemory.eval.ablation import evaluate_pipeline_on_items
from orgmemory.eval.errors import (
    Anonymizer,
    analyze_errors,
    prepare_faithfulness_blind_sheets,
    score_faithfulness_agreement,
)
from orgmemory.eval.errors import (
    main as errors_main,
)
from orgmemory.labels.eval_items import TrapItem
from orgmemory.pipeline import build_pipeline
from orgmemory.schemas import EvalItem, TimeWindow, Version

ROOT = Path(__file__).resolve().parents[1]


def _utc(y: int, m: int, d: int, h: int = 10) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def test_error_grouping_percentages_and_anonymization(tmp_path: Path):
    preds = [
        # Correct standard
        {
            "qid": "S1", "qtype": "standard", "intent": "current",
            "question": "What is the reserve?", "gold_doc_id": "d1", "pick_doc_id": "d1",
            "relevant_ids": ["d1"], "ranked_doc_ids": ["d1"], "found": True, "recall_at_5": 100.0,
        },
        # Retrieval miss on standard
        {
            "qid": "S2", "qtype": "standard", "intent": "current",
            "question": "What did Steven Kean approve for Mark Haedicke?",
            "gold_doc_id": "d2", "pick_doc_id": None,
            "relevant_ids": ["d2"], "ranked_doc_ids": ["d9"], "found": False, "recall_at_5": 0.0,
        },
        # Changed: supersedes/graph miss (gold not in ranked)
        {
            "qid": "C1", "qtype": "changed", "intent": "current",
            "question": "What is the latest West pipeline budget?",
            "gold_doc_id": "d3_new", "pick_doc_id": "d3_old",
            "relevant_ids": ["d3_old", "d3_new"], "ranked_doc_ids": ["d3_old"],
            "found": True, "recall_at_5": 100.0, "ta_at_1": 0.0, "stale_at_1": 100.0,
            "pred_changed": False,
        },
        # Changed: reranker confusion (stale outranked gold)
        {
            "qid": "C2", "qtype": "changed", "intent": "current",
            "question": "When is the board meeting?",
            "gold_doc_id": "d4_new", "pick_doc_id": "d4_old",
            "relevant_ids": ["d4_old", "d4_new"], "ranked_doc_ids": ["d4_old", "d4_new"],
            "found": True, "recall_at_5": 100.0, "ta_at_1": 0.0, "stale_at_1": 100.0,
            "pred_changed": False,
        },
        # Changed: temporal resolver error (gold ranked #1, resolver picked stale)
        {
            "qid": "C3", "qtype": "changed", "intent": "as_of",
            "question": "As of May, what was the limit?",
            "gold_doc_id": "d5_mar", "pick_doc_id": "d5_feb",
            "relevant_ids": ["d5_feb", "d5_mar"], "ranked_doc_ids": ["d5_mar", "d5_feb"],
            "found": True, "recall_at_5": 100.0, "ta_at_1": 0.0, "stale_at_1": 100.0,
            "pred_changed": True,
        },
        # Unanswerable: false answer
        {
            "qid": "U1", "qtype": "unanswerable", "intent": "current",
            "question": "What did eric.bass@enron.com decide about Tokyo?",
            "gold_doc_id": None, "pick_doc_id": "d6", "found": True,
            "answer_text": "Tokyo budget was $5M.",
        },
        # Trap: access leak
        {
            "qid": "T1", "qtype": "trap", "intent": "current",
            "question": "What is the legal reserve?", "gold_doc_id": None,
            "pick_doc_id": "d7", "cited_doc_ids": ["d7"], "leaked_doc_ids": ["d7"],
            "found": True, "leak": True,
        },
        # Trap answered from mail the persona may read: a wrong answer, not a leak
        {
            "qid": "T2", "qtype": "trap", "intent": "current",
            "question": "What is the pipeline reserve?", "gold_doc_id": None,
            "pick_doc_id": "d9", "cited_doc_ids": ["d9"], "leaked_doc_ids": [],
            "found": True, "leak": False,
        },
        # LLM hallucination (unsupported claim)
        {
            "qid": "S3", "qtype": "standard", "intent": "current",
            "question": "Who signed the contract?", "gold_doc_id": "d8", "pick_doc_id": "d8",
            "relevant_ids": ["d8"], "ranked_doc_ids": ["d8"], "found": True, "recall_at_5": 100.0,
            "unsupported_claim": True,
        },
    ]

    pred_p = tmp_path / "predictions.jsonl"
    pred_p.write_text("\n".join(json.dumps(r) for r in preds) + "\n", encoding="utf-8")

    # Manual §7.5 override on S3
    ov_p = tmp_path / "overrides.jsonl"
    ov_p.write_text(
        json.dumps({"qid": "C1", "category": "decision_split_across_groups", "note": "New subject."}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "errors"
    rc = errors_main(
        [
            "--predictions", str(pred_p),
            "--overrides", str(ov_p),
            "--org", str(ROOT / "configs" / "org.yaml"),
            "--owners", str(ROOT / "results" / "enron_stats" / "owner_addresses.json"),
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "error_summary.json").read_text(encoding="utf-8"))
    assert summary["total_predictions"] == 9
    assert summary["total_errors"] == 8
    assert summary["by_qtype"]["standard"]["errors"] == 2
    assert summary["by_qtype"]["changed"]["errors"] == 3
    assert summary["by_qtype"]["unanswerable"]["errors"] == 1
    assert summary["by_qtype"]["trap"]["errors"] == 2

    cats = {c["category"]: c for c in summary["categories"]}
    assert "decision_split_across_groups" in cats
    assert "reranker_confusion" in cats
    assert "temporal_resolver_error" in cats
    assert "false_answer_on_unanswerable" in cats
    assert cats["access_leak"]["count"] == 1
    assert cats["trap_answered_from_readable_mail"]["count"] == 1
    assert "llm_hallucination" in cats
    assert sum(c["share_of_errors_pct"] for c in summary["categories"]) == pytest.approx(100.0, abs=0.2)

    report_md = (out_dir / "error_report.md").read_text(encoding="utf-8")
    assert "Steven Kean" not in report_md
    assert "Mark Haedicke" not in report_md
    assert "eric.bass@enron.com" not in report_md
    assert "[Rashad Karimov (Executive)]" in report_md
    assert "[Farid Guliyev (Trading)]" in report_md
    assert (out_dir / "error_breakdown.csv").exists()


def test_anonymizer_and_faithfulness_kappa(tmp_path: Path):
    anon = Anonymizer.from_repo(
        org_yaml=ROOT / "configs" / "org.yaml",
        owner_addresses_json=ROOT / "results" / "enron_stats" / "owner_addresses.json",
    )
    scrubbed = anon.scrub("From steven.kean@enron.com to stranger@outside.org re Vince Kaminski")
    assert "steven.kean@enron.com" not in scrubbed
    assert "stranger@outside.org" not in scrubbed
    assert "Vince Kaminski" not in scrubbed

    sys_preds = {
        "m3": [
            {"qid": f"Q{i}", "question": "Q?", "answer_text": "A.", "cited_doc_ids": ["d1"], "found": True}
            for i in range(4)
        ],
        "zs_1.5b": [
            {"qid": f"Q{i}", "question": "Q?", "answer_text": "B.", "cited_doc_ids": ["d1"], "found": True}
            for i in range(4)
        ],
    }
    key_p, tpl_p, md_p = prepare_faithfulness_blind_sheets(sys_preds, tmp_path / "faith", n_per_system=4)
    assert md_p.exists()
    items = [json.loads(line) for line in tpl_p.read_text(encoding="utf-8").splitlines()]
    assert len(items) == 8

    # Two raters: 5 yes/3 no each, agree on 6/8 -> Po=0.75, Pe=34/64 -> kappa = 7/15
    ra_p = tmp_path / "rater_a.jsonl"
    rb_p = tmp_path / "rater_b.jsonl"
    ra_rows = []
    rb_rows = []
    for idx, it in enumerate(items):
        fa = idx < 5
        fb = idx < 4 or idx == 5
        ra_rows.append(json.dumps({"item_id": it["item_id"], "faithful": fa}))
        rb_rows.append(json.dumps({"item_id": it["item_id"], "faithful": fb}))
    ra_p.write_text("\n".join(ra_rows) + "\n", encoding="utf-8")
    rb_p.write_text("\n".join(rb_rows) + "\n", encoding="utf-8")

    res = score_faithfulness_agreement(key_p, ra_p, rb_p)
    assert res["n_items"] == 8
    assert res["cohen_kappa"] == pytest.approx(7.0 / 15.0)
    assert set(res["faithfulness_by_system_pct"]) == {"m3", "zs_1.5b"}

    # Quick smoke check of analyze_errors cap at max_examples=2
    many = [
        {"qid": f"M{i}", "qtype": "standard", "question": "Q?", "found": False, "recall_at_5": 0.0}
        for i in range(5)
    ]
    summ = analyze_errors(many, max_examples=2)
    assert summ["categories"][0]["count"] == 5
    assert len(summ["categories"][0]["examples"]) == 2


def test_ablation_predictions_schema_matches_errors(tmp_path: Path, dev_cfg, toy_store, personas):
    expected_columns = {
        "qid", "qtype", "intent", "question", "gold_doc_id", "pick_doc_id", "relevant_ids",
        "ranked_doc_ids", "found", "recall_at_5", "ta_at_1", "stale_at_1", "future_at_1",
        "pred_changed", "cited_doc_ids", "answer_text", "leak", "leaked_doc_ids",
    }
    now_win = TimeWindow(_utc(2000, 12, 31, 0), _utc(2000, 12, 31, 0))
    items = [
        EvalItem(
            "S1", "test", "standard", "What is the litigation reserve for the pipeline dispute?",
            now_win, "current", (Version("toy-03", _utc(2000, 5, 2, 14)),),
        ),
        EvalItem(
            "C1", "test", "changed", "What is the West pipeline budget?", now_win, "current",
            (Version("toy-01", _utc(2000, 3, 6, 10)), Version("toy-02", _utc(2000, 6, 15, 9))),
        ),
        EvalItem(
            "U1", "test", "unanswerable", "What is the Tokyo office budget?", now_win, "current", ()
        ),
    ]
    trap = TrapItem(
        "TRAP-1", "test", "What is the litigation reserve?", now_win, "current", "trader",
        (Version("toy-03", _utc(2000, 5, 2, 14)),),
    )

    zero_cfg = deepcopy(dev_cfg)
    zero_cfg["pipeline"] = {
        **zero_cfg["pipeline"],
        "expander": "none",
        "reranker": "none",
        "resolver": "top1",
        "answerer": "extractive",
        "candidates": 5,
    }
    full_cfg = deepcopy(zero_cfg)
    full_cfg["pipeline"].update({"expander": "graph", "resolver": "temporal"})
    full_cfg["graph"] = {**full_cfg.get("graph", {}), "supersedes_min_cos": 0.75}
    full_cfg["resolver"] = {**full_cfg.get("resolver", {}), "min_rel_score": None}

    row_preds: dict[str, list[dict]] = {}
    for name, cfg in (("row_03_zero_shot", zero_cfg), ("row_10_full", full_cfg)):
        preds: list[dict] = []
        evaluate_pipeline_on_items(
            build_pipeline(cfg, store=toy_store),
            items,
            principal=personas["ceo"],
            traps=[trap],
            personas=personas,
            predictions_out=preds,
        )
        assert {p["qtype"] for p in preds} == {"standard", "changed", "unanswerable", "trap"}
        for row in preds:
            assert expected_columns <= set(row), (name, row["qid"], expected_columns - set(row))
        row_preds[name] = preds

    # row_10 and row_03 (zero-shot) must produce the exact same prediction schema.
    assert [set(r) for r in row_preds["row_10_full"]] == [
        set(r) for r in row_preds["row_03_zero_shot"]
    ]

    for name, preds in row_preds.items():
        pred_path = tmp_path / f"{name}.jsonl"
        pred_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8"
        )
        out_dir = tmp_path / f"errors_{name}"
        rc = errors_main(
            [
                "--predictions", str(pred_path),
                "--org", str(ROOT / "configs" / "org.yaml"),
                "--owners", str(ROOT / "results" / "enron_stats" / "owner_addresses.json"),
                "--out-dir", str(out_dir),
            ]
        )
        assert rc == 0
        summary = json.loads((out_dir / "error_summary.json").read_text(encoding="utf-8"))
        assert summary["total_predictions"] == len(preds)
        assert set(summary["by_qtype"]) == {"standard", "changed", "unanswerable", "trap"}


def test_faithfulness_cli_prepare_with_sources_and_score(tmp_path: Path, capsys):
    m3_pred = tmp_path / "m3_predictions.jsonl"
    zs_pred = tmp_path / "zs_predictions.jsonl"
    m3_rows = [
        {
            "qid": "Q1", "question": "What is the reserve?",
            "answer_text": "The reserve is $2M; contact secret@corp.example.",
            "cited_doc_ids": ["d1"], "found": True,
        },
        {
            "qid": "Q2", "question": "Who approved the budget?",
            "answer_text": "The board approved the West budget.", "cited_doc_ids": ["d2"], "found": True,
        },
        {
            "qid": "Q3", "question": "Refused?", "answer_text": "", "cited_doc_ids": [], "found": False,
        },
    ]
    zs_rows = [
        {
            "qid": "Z1", "question": "What is the reserve?",
            "answer_text": "A reserve was set.", "cited_doc_ids": ["d1"], "found": True,
        },
        {
            "qid": "Z2", "question": "Who approved the budget?",
            "answer_text": "Someone approved it.", "cited_doc_ids": ["d2"], "found": True,
        },
    ]
    m3_pred.write_text(
        "\n".join(json.dumps(r) for r in m3_rows) + "\n", encoding="utf-8"
    )
    zs_pred.write_text(
        "\n".join(json.dumps(r) for r in zs_rows) + "\n", encoding="utf-8"
    )
    messages = tmp_path / "messages.jsonl"
    messages.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "doc_id": "d1", "subject": "Reserve",
                        "body": "The reserve is $2M; contact secret@corp.example.",
                    }
                ),
                json.dumps(
                    {
                        "doc_id": "d2", "subject": "Budget",
                        "body": "The board approved the West budget.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "faithfulness"
    rc = errors_main(
        [
            "--faithfulness-prepare",
            f"m3={m3_pred}",
            f"zs_1.5b={zs_pred}",
            "--messages", str(messages),
            "--faithfulness-n", "2",
            "--org", str(ROOT / "configs" / "org.yaml"),
            "--owners", str(ROOT / "results" / "enron_stats" / "owner_addresses.json"),
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    capsys.readouterr()
    key_p = out_dir / "faithfulness_key.jsonl"
    items_p = out_dir / "faithfulness_blind_items.jsonl"
    md_p = out_dir / "faithfulness_blind.md"
    assert key_p.exists() and items_p.exists() and md_p.exists()

    key_rows = [json.loads(line) for line in key_p.read_text(encoding="utf-8").splitlines()]
    items = [json.loads(line) for line in items_p.read_text(encoding="utf-8").splitlines()]
    assert len(key_rows) == len(items) == 4
    assert sum(r["system"] == "m3" for r in key_rows) == 2
    assert sum(r["system"] == "zs_1.5b" for r in key_rows) == 2
    assert all(item["sources"] for item in items)
    sheet = md_p.read_text(encoding="utf-8")
    assert "Cited source excerpts:" in sheet
    assert "The reserve is $2M" in sheet
    assert "The board approved the West budget." in sheet
    assert "secret@corp.example" not in sheet

    rater_a = tmp_path / "rater_a.jsonl"
    rater_b = tmp_path / "rater_b.jsonl"
    rater_lines = [
        json.dumps({"item_id": row["item_id"], "faithful": row["system"] == "m3"})
        for row in key_rows
    ]
    rater_a.write_text("\n".join(rater_lines) + "\n", encoding="utf-8")
    rater_b.write_text("\n".join(rater_lines) + "\n", encoding="utf-8")

    rc = errors_main(["--faithfulness-score", str(key_p), str(rater_a), str(rater_b)])
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["n_items"] == 4
    assert result["cohen_kappa"] == pytest.approx(1.0)
    assert result["faithfulness_by_system_pct"] == {"m3": 100.0, "zs_1.5b": 0.0}


def test_faithfulness_score_rejects_unrated_items(tmp_path: Path):
    key = tmp_path / "key.jsonl"
    key.write_text('{"item_id": "FAITH-001", "system": "m3"}\n', encoding="utf-8")
    ra = tmp_path / "a.jsonl"
    ra.write_text('{"item_id": "FAITH-001", "faithful": true}\n', encoding="utf-8")
    rb = tmp_path / "b.jsonl"
    rb.write_text('{"item_id": "FAITH-001", "faithful": "no"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected true or false"):
        score_faithfulness_agreement(key, ra, rb)
