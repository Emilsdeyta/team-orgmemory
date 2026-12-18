"""Tests for ablation configs, hypothesis verdicts, single-run test lock, and dry-run (#19)."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from orgmemory.eval.ablation import (
    QuestionOutcome,
    check_readiness,
    discover_row_configs,
    evaluate_pipeline_on_items,
    judge_hypotheses,
    mcnemar_test,
    paired_bootstrap,
    run_ablation,
    score_item,
)
from orgmemory.eval.ablation import (
    main as ablation_main,
)
from orgmemory.labels.eval_items import ItemMeta, ParsedRecord, TrapItem, write_records
from orgmemory.schemas import Answer, Candidate, EvalItem, Resolution, TimeWindow, Version
from orgmemory.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "tests" / "fixtures" / "toy_org.jsonl"


def utc(y: int, m: int, d: int, h: int = 10) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def test_all_12_ablation_configs_discoverable_and_valid():
    configs = discover_row_configs(ROOT / "configs" / "ablation")
    rows = [
        str(load_config(p, default=ROOT / "configs" / "default.yaml")["ablation"]["row"])
        for p in configs
    ]
    assert rows == ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "10q"]

    readiness = check_readiness(configs, default_cfg=ROOT / "configs" / "default.yaml")
    assert readiness["total_rows"] == 12
    assert readiness["all_ready"], readiness["rows"]  # every stage is registered
    frozen = check_readiness(configs, default_cfg=ROOT / "configs" / "default.yaml", require_frozen_dev=True)
    assert frozen["all_ready"], [r for r in frozen["rows"] if not r["ready"]]  # thresholds decided on dev


def test_score_item_and_paired_statistics():
    win = TimeWindow(utc(2000, 5, 1), utc(2000, 5, 31))
    chg = EvalItem(
        "C1",
        "test",
        "changed",
        "As of May 2000, what is the budget?",
        win,
        "as_of",
        (Version("d_mar", utc(2000, 3, 6)), Version("d_jun", utc(2000, 6, 15))),
    )
    cand_mar = Candidate("d_mar", "d_mar:0", utc(2000, 3, 6), "g1", scores={"s": 0.9})
    cand_jun = Candidate("d_jun", "d_jun:0", utc(2000, 6, 15), "g1", scores={"s": 0.8})

    # Correct as_of answer
    ans_ok = Answer(
        found=True,
        sentences=[("The budget was $2M.", ("d_mar",))],
        resolution=Resolution(as_of=cand_mar, current=cand_jun, changed=True, timeline=[cand_mar, cand_jun]),
        timings_ms={"retrieve": 4.0, "rerank": 6.0},
    )
    out_ok = score_item(chg, ans_ok)
    assert out_ok.ta_at_1 == 100.0
    assert out_ok.stale_at_1 == 0.0
    assert out_ok.future_at_1 == 0.0
    assert out_ok.retrieval_ms == 10.0

    # Future-leak error on as_of
    ans_fut = Answer(
        found=True,
        sentences=[("Reduced to $1.5M.", ("d_jun",))],
        resolution=Resolution(as_of=cand_jun, current=cand_jun, changed=False, timeline=[cand_jun]),
    )
    out_fut = score_item(chg, ans_fut)
    assert out_fut.ta_at_1 == 0.0
    assert out_fut.future_at_1 == 100.0

    diff, lo, hi = paired_bootstrap([100.0] * 30, [0.0] * 30, n_resamples=500)
    assert diff == 100.0 and lo == 100.0 and hi == 100.0

    mc = mcnemar_test([True] * 10 + [False] * 10, [False] * 10 + [False] * 10)
    assert mc["a_only"] == 10 and mc["b_only"] == 0 and mc["p_value"] < 0.005


def test_judge_hypotheses_verdicts():
    def _mk(qid: str, qtype: str, r5: float, ta: float, stale: float) -> QuestionOutcome:
        return QuestionOutcome(
            qid=qid,
            qtype=qtype,
            intent="current",
            recall_at_1=r5,
            recall_at_5=r5,
            recall_at_10=r5,
            mrr_at_10=r5,
            ta_at_1=ta if qtype == "changed" else None,
            stale_at_1=stale if qtype == "changed" else None,
            future_at_1=None,
            pred_changed=(qtype == "changed"),
            gold_changed=(qtype == "changed"),
            found=True,
            retrieval_ms=5.0,
        )

    rows = {"2": [], "4": [], "5": [], "8": [], "9": [], "10": []}
    for i in range(40):
        qid_s = f"S-{i}"
        qid_c = f"C-{i}"
        for r in rows:
            rows[r].append(_mk(qid_s, "standard", 80.0, 0.0, 0.0))
        rows["2"].append(_mk(qid_c, "changed", 60.0, 40.0, 40.0))
        rows["4"].append(_mk(qid_c, "changed", 70.0, 50.0, 30.0))
        rows["5"].append(_mk(qid_c, "changed", 80.0, 40.0, 40.0))  # +10 Recall@5 over row 2
        rows["8"].append(_mk(qid_c, "changed", 80.0, 60.0, 25.0))
        rows["9"].append(_mk(qid_c, "changed", 80.0, 65.0, 25.0))
        rows["10"].append(_mk(qid_c, "changed", 85.0, 85.0, 5.0))  # beats 9 on Stale, 8 & 4 on TA

    verdicts = judge_hypotheses(rows, n_resamples=500, seed=42)
    assert verdicts["H1"]["verdict"] == "Supported"
    assert verdicts["H2a"]["verdict"] == "Supported"
    assert verdicts["H2b"]["verdict"] == "Supported"
    assert verdicts["H2c"]["verdict"] == "Supported"
    assert verdicts["H2-NI"]["verdict"] == "Supported"


def test_run_ablation_end_to_end_and_single_run_lock(tmp_path: Path):
    # Create two synthetic ablation configs pointing to the registered toy pipeline
    base_cfg = tmp_path / "base.yaml"
    base_cfg.write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "corpus": {"tenant": "toy", "messages": str(TOY), "now": "2000-12-31"},
                "pipeline": {
                    "planner": "fixed_clock",
                    "retriever": "token_overlap",
                    "expander": "none",
                    "reranker": "none",
                    "resolver": "top1",
                    "answerer": "extractive",
                    "candidates": 5,
                },
                "personas": {
                    "ceo": {"user_id": "ceo@org.test", "role": "executive"},
                    "trader": {"user_id": "tom@org.test", "role": "employee", "departments": ["trading"]},
                },
                "graph": {"supersedes_min_cos": 0.75},
                "resolver": {"min_rel_score": 0.2},
                "answer": {"abstain_min_score": 0.1},
                "eval": {"bootstrap_resamples": 200, "ci": 0.95},
            }
        ),
        encoding="utf-8",
    )
    row1 = tmp_path / "row_01_toy.yaml"
    row1.write_text(yaml.safe_dump({"ablation": {"row": "1", "role": "toy-base"}}), encoding="utf-8")
    row2 = tmp_path / "row_02_toy.yaml"
    row2.write_text(  # a row may name its own seeds (10q: the exported seed-42 system)
        yaml.safe_dump({"ablation": {"row": "2", "role": "toy-alt", "seeds": [42]}}), encoding="utf-8"
    )

    now_win = TimeWindow(utc(2000, 12, 31, 0), utc(2000, 12, 31, 0))
    q_path = tmp_path / "dev.jsonl"
    t_path = tmp_path / "traps.jsonl"
    write_records(
        [
            ParsedRecord(
                EvalItem(
                    "Q1", "val", "standard", "What is the litigation reserve?", now_win, "current",
                    (Version("toy-03", utc(2000, 5, 2, 14)),),
                ),
                ItemMeta(),
            ),
            ParsedRecord(
                EvalItem(
                    "Q2", "val", "changed", "What is the West pipeline budget?", now_win, "current",
                    (Version("toy-01", utc(2000, 3, 6, 10)), Version("toy-02", utc(2000, 6, 15, 9))),
                ),
                ItemMeta(),
            ),
            ParsedRecord(
                EvalItem(
                    "Q3", "val", "unanswerable", "What is the Tokyo office budget?", now_win, "current", ()
                ),
                ItemMeta(),
            ),
        ],
        q_path,
    )
    write_records(
        [
            ParsedRecord(
                TrapItem(
                    "TRAP-1", "test", "What is the litigation reserve?", now_win, "current", "trader",
                    (Version("toy-03", utc(2000, 5, 2, 14)),),
                ),
                ItemMeta(),
            )
        ],
        t_path,
    )

    out_dir = tmp_path / "results_ablation"
    runs_dir = tmp_path / "runs"

    # Dry run on dev succeeds
    dry = run_ablation(
        row_configs=[row1, row2],
        default_cfg=base_cfg,
        questions_path=q_path,
        mode="dev",
        dry_run=True,
    )
    assert dry["readiness"]["all_ready"] is True

    # Single-run test execution writes outputs and lock file
    res = run_ablation(
        row_configs=[row1, row2],
        default_cfg=base_cfg,
        questions_path=q_path,
        traps_path=t_path,
        mode="test",
        seeds=(13, 42),
        out_dir=out_dir,
        runs_dir=runs_dir,
    )
    assert len(res["run_ids"]) == 3  # row 1: seeds 13 and 42; row 2: seed 42 only
    assert (out_dir / "ablation_per_seed.csv").exists()
    assert (out_dir / "ablation_table.csv").exists()
    assert (out_dir / "ablation_table.md").exists()
    assert (out_dir / "verdicts.json").exists()
    assert (out_dir / "test_run_lock.json").exists()

    df_seed = pd.read_csv(out_dir / "ablation_per_seed.csv")
    assert len(df_seed) == 3 and list(df_seed[df_seed["row"].astype(str) == "2"]["seed"]) == [42]
    assert all(df_seed["leak_rate"] == 0.0)

    # Second test run MUST be blocked by the single-run lock
    with pytest.raises(RuntimeError, match="already evaluated"):
        run_ablation(
            row_configs=[row1, row2],
            default_cfg=base_cfg,
            questions_path=q_path,
            mode="test",
            out_dir=out_dir,
            runs_dir=runs_dir,
        )

    # CLI requires --once in test mode
    with pytest.raises(SystemExit):
        ablation_main(["--mode", "test"])


def test_evaluate_pipeline_uses_rerank_ranking_not_resolver_timeline(pipe, personas):
    orig_reranker = pipe.reranker

    class _StubRetriever:
        def retrieve(self, plan, readable, k):
            return [
                Candidate("toy-01", "toy-01:0", utc(2000, 3, 6), "g1", scores={"s": 0.9}),
                Candidate("toy-02", "toy-02:0", utc(2000, 6, 15), "g1", scores={"s": 0.7}),
                Candidate("toy-03", "toy-03:0", utc(2000, 5, 2), "g2", scores={"s": 0.5}),
            ]

    pipe.retriever = _StubRetriever()
    now_win = TimeWindow(utc(2000, 12, 31, 0), utc(2000, 12, 31, 0))
    item = EvalItem(
        "Q-RANK",
        "val",
        "standard",
        "What litigation reserve was set?",
        now_win,
        "current",
        (Version("toy-03", utc(2000, 5, 2)),),
    )

    preds: list[dict] = []
    outcomes, _ = evaluate_pipeline_on_items(
        pipe,
        [item],
        principal=personas["ceo"],
        predictions_out=preds,
    )
    assert pipe.reranker is orig_reranker
    assert outcomes[0].recall_at_1 == 0.0
    assert outcomes[0].recall_at_5 == 100.0
    assert outcomes[0].mrr_at_10 == pytest.approx(100.0 / 3.0)
    assert preds[0]["ranked_doc_ids"] == ["toy-01", "toy-02", "toy-03"]

    # Even if abstain_min_score causes found=False, retrieval Recall/MRR still reflect ranked candidates
    pipe.abstain_min_score = 10.0
    preds_abstain: list[dict] = []
    outcomes_abstain, _ = evaluate_pipeline_on_items(
        pipe,
        [item],
        principal=personas["ceo"],
        predictions_out=preds_abstain,
    )
    assert outcomes_abstain[0].found is False
    assert outcomes_abstain[0].recall_at_5 == 100.0
    assert outcomes_abstain[0].mrr_at_10 == pytest.approx(100.0 / 3.0)
    assert preds_abstain[0]["ranked_doc_ids"] == ["toy-01", "toy-02", "toy-03"]


def test_off_thresholds_count_as_tuned_and_switch_the_cut_off_off(tmp_path):
    from orgmemory.utils.config import threshold

    assert threshold(None) is None and threshold("off") is None and threshold("OFF ") is None
    assert threshold(False) is None  # an unquoted YAML `off` arrives as False
    assert threshold(0.5) == 0.5 and threshold("2") == 2.0

    row = tmp_path / "row_10_full.yaml"
    row.write_text(
        (ROOT / "configs" / "ablation" / "row_10_full.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    for value, ready_fields in (("null", True), ('"off"', False)):
        cfg = tmp_path / f"default_{value.strip(chr(34))}.yaml"
        text = (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
        for key in ("min_rel_score", "supersedes_min_cos", "abstain_min_score"):
            text = re.sub(rf"(\n\s*{key}:)\s*\S+", rf"\1 {value}", text)
        cfg.write_text(text, encoding="utf-8")
        res = check_readiness([row], default_cfg=cfg, require_frozen_dev=True)
        assert bool(res["rows"][0]["unfrozen_fields"]) is ready_fields
