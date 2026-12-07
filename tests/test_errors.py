"""Tests for #20 error analysis, anonymization, faithfulness kappa, and report generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orgmemory.eval.errors import (
    Anonymizer,
    analyze_errors,
    prepare_faithfulness_blind_sheets,
    score_faithfulness_agreement,
)
from orgmemory.eval.errors import (
    main as errors_main,
)

ROOT = Path(__file__).resolve().parents[1]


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
    assert summary["total_predictions"] == 8
    assert summary["total_errors"] == 7
    assert summary["by_qtype"]["standard"]["errors"] == 2
    assert summary["by_qtype"]["changed"]["errors"] == 3
    assert summary["by_qtype"]["unanswerable"]["errors"] == 1
    assert summary["by_qtype"]["trap"]["errors"] == 1

    cats = {c["category"]: c for c in summary["categories"]}
    assert "decision_split_across_groups" in cats
    assert "reranker_confusion" in cats
    assert "temporal_resolver_error" in cats
    assert "false_answer_on_unanswerable" in cats
    assert "access_leak" in cats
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
