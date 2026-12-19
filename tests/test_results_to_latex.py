"""Tests for the results -> LaTeX generator and Results scaffolding (#19/#20/#27)."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "results_to_latex.py"
_SPEC = importlib.util.spec_from_file_location("results_to_latex", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
rtl = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rtl)


def test_missing_results_generate_clean_tbd_scaffolding(tmp_path: Path):
    out = tmp_path / "generated"
    outputs = rtl.generate_all(tmp_path / "results", out)
    assert set(outputs) == {"ablation_table", "verdicts_table", "errors_table", "access_table"}

    ablation = (out / "ablation_table.tex").read_text(encoding="utf-8")
    assert r"\label{tab:ablation}" in ablation
    for row_id in rtl.ABLATION_ROWS:
        assert re.search(rf"^{re.escape(row_id)} & ", ablation, flags=re.M), row_id
    assert ablation.count("[TBD]") >= 12 * len(rtl.ABLATION_METRICS)

    verdicts = (out / "verdicts_table.tex").read_text(encoding="utf-8")
    assert r"\label{tab:verdicts}" in verdicts
    for hid in rtl.VERDICT_IDS:
        assert re.search(rf"^{re.escape(hid)} & ", verdicts, flags=re.M), hid
    assert "[TBD]" in verdicts

    errors = (out / "errors_table.tex").read_text(encoding="utf-8")
    assert r"\label{tab:errors}" in errors and r"\label{tab:errors-by-type}" in errors
    for category in rtl.ERROR_SCAFFOLD:
        assert category.replace("_", r"\_") in errors
    assert "[TBD]" in errors
    assert "bench_table" not in outputs

    access = (out / "access_table.tex").read_text(encoding="utf-8")
    assert r"\label{tab:access}" in access
    for label, _ in rtl.ACCESS_SCAFFOLD:
        assert f"{label} & [TBD] & [TBD] & [TBD] & [TBD]" in access


def test_generator_renders_real_result_schemas(tmp_path: Path):
    results = tmp_path / "results"
    ablation_dir = results / "ablation"
    ablation_dir.mkdir(parents=True)
    fieldnames = ["row", "role", "n_seeds"]
    for metric, _ in rtl.ABLATION_METRICS:
        fieldnames += [f"{metric}_mean", f"{metric}_sd"]
    with (ablation_dir / "ablation_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row_id, role, seeds, recall, stale, p95 in (
            ("1", "B0", 3, 50.0, 0.0, 1250.0),
            ("10", "full system", 3, 88.0, 5.0, 900.0),
            ("10q", "deployed system", 1, 90.0, 4.0, 800.0),
        ):
            record = {"row": row_id, "role": role, "n_seeds": seeds}
            for metric, _ in rtl.ABLATION_METRICS:
                value = recall if metric in ("recall_at_5", "mrr_at_10") else stale
                if metric == "p95_retrieval_ms":
                    value = p95
                if metric in ("leak_rate",):
                    value = 0.0
                record[f"{metric}_mean"] = value
                record[f"{metric}_sd"] = 1.0 if seeds > 1 else 0.0
            writer.writerow(record)

    verdicts = {
        "H1": {
            "comparison": "row 5 vs 2 (Recall@5)",
            "delta": 8.0,
            "ci_low": 1.25,
            "ci_high": 14.75,
            "verdict": "Supported",
        },
        "H2a": {
            "comparison": "row 10 vs 9 (Stale@1)",
            "delta": -4.5,
            "ci_low": -8.0,
            "ci_high": -1.0,
            "verdict": "Supported",
        },
        "H2b": {
            "comparison": "row 10 vs 8 (TA@1)",
            "delta": 3.0,
            "ci_low": 0.5,
            "ci_high": 5.5,
            "verdict": "Supported",
        },
        "H2c": {
            "comparison": "row 10 vs 4 (TA@1)",
            "delta": 6.0,
            "ci_low": 2.0,
            "ci_high": 10.0,
            "verdict": "Supported",
        },
        "H2-NI": {
            "comparison": "row 10 vs rows {9, 8, 4} (standard Recall@5)",
            "checks": {},
            "verdict": "Supported",
        },
        "H3": {
            "comparison": "M3 LoRA vs 1.5B zero-shot (unsupported claim share)",
            "delta": -0.12,
            "ci_low": -0.2,
            "ci_high": -0.04,
            "verdict": "Supported",
        },
    }
    (ablation_dir / "verdicts.json").write_text(json.dumps(verdicts), encoding="utf-8")

    error_dir = results / "errors"
    error_dir.mkdir(parents=True)
    error_summary = {
        "total_predictions": 10,
        "total_errors": 4,
        "overall_error_rate_pct": 40.0,
        "by_qtype": {
            "standard": {"total": 5, "errors": 1, "error_rate_pct": 20.0},
            "changed": {"total": 4, "errors": 2, "error_rate_pct": 50.0},
            "unanswerable": {"total": 1, "errors": 1, "error_rate_pct": 100.0},
        },
        "categories": [
            {
                "category": "retrieval_miss",
                "count": 3,
                "share_of_errors_pct": 75.0,
                "share_of_total_pct": 30.0,
            },
            {
                "category": "llm_hallucination",
                "count": 1,
                "share_of_errors_pct": 25.0,
                "share_of_total_pct": 10.0,
            },
        ],
    }
    (error_dir / "error_summary.json").write_text(json.dumps(error_summary), encoding="utf-8")

    bench_dir = results / "bench"
    bench_dir.mkdir(parents=True)
    (bench_dir / "bench_raw.json").write_text(
        json.dumps(
            {
                "hardware": {"cpu_cores": 4, "cpu_model": "test CPU", "ram_total_gb": 16.0},
                "retrieval_total": {"p50_ms": 500.0, "p95_ms": 1500.0},
                "end_to_end": {"p95_ms": 3500.0},
                "ttft_ms": {"p95_ms": 1200.0},
                "peak_rss_mb": 512.5,
                "throughput_qps": 1.25,
                "cost_per_1k_queries_usd": 0.1234,
                "artifact_sizes_mb": {"total_artifacts_mb": 1234.5},
            }
        ),
        encoding="utf-8",
    )
    access_dir = results / "access"
    access_dir.mkdir(parents=True)
    (access_dir / "access_eval.json").write_text(
        json.dumps(
            {
                "traps": {
                    "asked": 40,
                    "leaks": 0,
                    "leak_rate": 0.0,
                    "refusal_accuracy": 100.0,
                },
                "questions_as_personas": {
                    "asked": 80,
                    "leaks": 0,
                    "leak_rate": 0.0,
                    "refusal_accuracy": 95.0,
                },
                "by_persona": {
                    "trader": {
                        "asked": 40,
                        "leaks": 0,
                        "leak_rate": 0.0,
                        "refusal_accuracy": 95.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "generated"
    outputs = rtl.generate_all(results, out)
    assert set(outputs) == {
        "ablation_table",
        "verdicts_table",
        "errors_table",
        "bench_table",
        "access_table",
    }

    ablation = (out / "ablation_table.tex").read_text(encoding="utf-8")
    row_1 = next(line for line in ablation.splitlines() if line.startswith("1 & "))
    assert r"50.0 $\pm$ 1.0" in row_1
    row_10q = next(line for line in ablation.splitlines() if line.startswith("10q & "))
    assert "90.0 &" in row_10q and r"\pm" not in row_10q
    row_missing = next(line for line in ablation.splitlines() if line.startswith("2 & "))
    assert "[TBD]" in row_missing

    verdict_text = (out / "verdicts_table.tex").read_text(encoding="utf-8")
    assert "+8.00" in verdict_text and "[+1.25, +14.75]" in verdict_text
    assert "Supported" in verdict_text
    h2ni = next(line for line in verdict_text.splitlines() if line.startswith("H2-NI & "))
    assert "--- & --- & Supported" in h2ni

    errors_text = (out / "errors_table.tex").read_text(encoding="utf-8")
    assert r"\texttt{retrieval\_miss} & 3 & 75.0 & 30.0" in errors_text
    assert "4 errors across 10 predictions (40.0\\%)" in errors_text
    assert r"\texttt{changed} & 4 & 2 & 50.0" in errors_text

    bench_text = (out / "bench_table.tex").read_text(encoding="utf-8")
    assert "1.50" in bench_text and "3.50" in bench_text and "512.5" in bench_text
    access_text = (out / "access_table.tex").read_text(encoding="utf-8")
    assert "40 & 0 & 0.0 & 100.0" in access_text
    assert "Persona: trader & 40 & 0 & 0.0 & 95.0" in access_text


def test_results_to_latex_cli_writes_outputs(tmp_path: Path):
    out = tmp_path / "generated"
    assert rtl.main(["--results-dir", str(tmp_path / "results"), "--out-dir", str(out)]) == 0
    assert (out / "ablation_table.tex").is_file()
    assert (out / "verdicts_table.tex").is_file()
    assert (out / "errors_table.tex").is_file()
    assert (out / "access_table.tex").is_file()


def test_report_wires_results_and_has_no_label_collisions():
    report_tex = (ROOT / "report" / "report.tex").read_text(encoding="utf-8")
    assert r"\input{sections/04_results}" in report_tex
    assert "% - Results (Role B: Orkhan)" not in report_tex
    results_tex = (ROOT / "report" / "sections" / "04_results.tex").read_text(encoding="utf-8")
    for required in (
        r"\input{generated/ablation_table}",
        r"\input{generated/verdicts_table}",
        r"\input{generated/errors_table}",
        r"\label{tab:faithfulness}",
        "H1",
        "H2a",
        "H2b",
        "H2c",
        "H2-NI",
        "H3",
        "Rater sheets were not completed",
        "Not reported",
    ):
        assert required in results_tex, required
    faithfulness_table = results_tex.split(r"\label{tab:faithfulness}", 1)[1].split(
        r"\end{table}", 1
    )[0]
    assert "[TBD]" not in faithfulness_table
    assert faithfulness_table.count("Not reported") == 3

    for name in ("verdicts_table", "errors_table", "access_table"):
        table = (ROOT / "report" / "generated" / f"{name}.tex").read_text(encoding="utf-8")
        assert table.count(r"\begin{adjustbox}{max width=\columnwidth}") == table.count(
            r"\begin{tabular}"
        )
        assert table.count(r"\end{adjustbox}") == table.count(r"\end{tabular}")

    for generated in (
        "ablation_table.tex",
        "verdicts_table.tex",
        "errors_table.tex",
        "access_table.tex",
    ):
        path = ROOT / "report" / "generated" / generated
        assert path.is_file()
        assert path.read_text(encoding="utf-8").startswith("% Generated by scripts/results_to_latex.py")

    labels = []
    for path in sorted((ROOT / "report").rglob("*.tex")):
        labels.extend(re.findall(r"\\label\{([^}]+)\}", path.read_text(encoding="utf-8")))
    duplicates = {label for label in labels if labels.count(label) > 1}
    assert not duplicates, duplicates
    assert {"tab:ablation", "tab:verdicts", "tab:errors", "tab:access", "tab:faithfulness"} <= set(labels)
