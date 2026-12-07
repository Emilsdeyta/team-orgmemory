"""Pre-release verification checklist for v1.0-final (issue #30).

    python scripts/release_check.py [--strict]

Checks:
  1. Frozen split SHA-256 matches ``.sha256`` and ``results/enron_stats/split_counts.json``.
  2. Verified corpus/split/question numbers match across DATA.md, ANNOTATION.md, paper
     sections, slides, and ``results/enron_stats/*.json``.
  3. Makefile targets exist (including flagging ``interim`` vs ``clean-data``).
  4. Presence of final submission deliverables (report.pdf, presentation.pdf,
     contribution_report.pdf, frozen question sets, guard/label/ablation/error/bench outputs,
     and clean git tree).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def check_split_integrity(root: Path = ROOT) -> dict[str, Any]:
    gz = root / "splits" / "enron_groups.csv.gz"
    sha_file = root / "splits" / "enron_groups.csv.gz.sha256"
    counts_file = root / "results" / "enron_stats" / "split_counts.json"
    actual = hashlib.sha256(gz.read_bytes()).hexdigest()
    expected_sha = sha_file.read_text(encoding="utf-8").split()[0]
    expected_json = json.loads(counts_file.read_text(encoding="utf-8"))["sha256"]
    ok = actual == expected_sha == expected_json
    return {"ok": ok, "sha256": actual}


def _has_number(text: str, value: int) -> bool:
    variants = (str(value), f"{value:,}", f"{value:,}".replace(",", " "))
    pat = "|".join(re.escape(v) for v in variants)
    return re.search(rf"(?<![\d,.])(?:{pat})(?![\d]|,\d|\.\d)", text) is not None


def check_document_consistency(root: Path = ROOT) -> dict[str, Any]:
    """Verify key numbers from results/enron_stats/*.json match across docs, paper, and slides."""
    clean = json.loads((root / "results" / "enron_stats" / "clean_counts.json").read_text(encoding="utf-8"))
    threads = json.loads(
        (root / "results" / "enron_stats" / "thread_counts.json").read_text(encoding="utf-8")
    )
    changes = json.loads(
        (root / "results" / "enron_stats" / "change_counts.json").read_text(encoding="utf-8")
    )
    splits = json.loads(
        (root / "results" / "enron_stats" / "split_counts.json").read_text(encoding="utf-8")
    )

    doc_specs: dict[Path, list[tuple[str, int]]] = {
        root / "DATA.md": [
            ("kept_messages", clean["kept"]),
            ("groups", threads["groups"]["count"]),
            ("announcements", changes["announcements"]),
            ("units", splits["units"]),
            ("train_messages", splits["train"]["messages"]),
            ("val_messages", splits["val"]["messages"]),
            ("test_messages", splits["test"]["messages"]),
            ("dev_total", 50),
            ("test_total", 250),
        ],
        root / "docs" / "ANNOTATION.md": [
            ("dev_total", 50),
            ("test_total", 250),
            ("traps_total", 40),
            ("kappa_overlap", 60),
        ],
        root / "report" / "sections" / "01_intro.tex": [
            ("files_read", clean["files_read"]),
            ("kept_messages", clean["kept"]),
            ("test_total", 250),
            ("traps_total", 40),
        ],
        root / "report" / "sections" / "02_data.tex": [
            ("files_read", clean["files_read"]),
            ("kept_messages", clean["kept"]),
            ("threads", threads["threads"]["count"]),
            ("groups", threads["groups"]["count"]),
            ("announcements", changes["announcements"]),
            ("units", splits["units"]),
            ("train_messages", splits["train"]["messages"]),
            ("val_messages", splits["val"]["messages"]),
            ("test_messages", splits["test"]["messages"]),
        ],
        root / "presentation" / "slides_eldar_problem_data.md": [
            ("files_read", clean["files_read"]),
            ("kept_messages", clean["kept"]),
            ("threads", threads["threads"]["count"]),
            ("groups", threads["groups"]["count"]),
            ("announcements", changes["announcements"]),
            ("units", splits["units"]),
            ("train_messages", splits["train"]["messages"]),
            ("val_messages", splits["val"]["messages"]),
            ("test_messages", splits["test"]["messages"]),
        ],
    }

    mismatches: list[str] = []
    checked_files: list[str] = []
    for path, checks in doc_specs.items():
        if not path.exists():
            mismatches.append(f"missing document: {path.relative_to(root)}")
            continue
        checked_files.append(str(path.relative_to(root)))
        text = path.read_text(encoding="utf-8")
        for label, num in checks:
            if not _has_number(text, num):
                mismatches.append(f"{path.relative_to(root)}: missing {label}={num:,}")

    return {"ok": not mismatches, "checked_files": checked_files, "mismatches": mismatches}


def check_makefile_targets(root: Path = ROOT) -> dict[str, Any]:
    mk = (root / "Makefile").read_text(encoding="utf-8")
    defined = set(re.findall(r"^([a-zA-Z0-9_-]+):", mk, flags=re.M))
    required = {
        "setup", "data", "interim", "threads", "changes", "split",
        "messages", "guard", "labels", "bench", "test", "lint", "reproduce",
    }
    missing = sorted(required - defined)
    notes = []
    if "clean-data" not in defined and "interim" in defined:
        notes.append("Makefile uses 'interim' (WORKPLAN.md refers to 'clean-data').")
    return {"ok": not missing, "missing": missing, "notes": notes}


def check_deliverables(root: Path = ROOT) -> dict[str, Any]:
    required_paths = [
        "report/report.pdf",
        "presentation/presentation.pdf",
        "contribution_report.pdf",
        "questions/dev.jsonl",
        "questions/test.jsonl",
        "questions/traps.jsonl",
        "results/enron_stats/guard_counts.json",
        "results/enron_stats/label_counts.json",
        "results/ablation/test_run_lock.json",
        "results/ablation/ablation_table.csv",
        "results/ablation/verdicts.json",
        "results/errors/error_summary.json",
        "results/bench/bench_raw.json",
    ]
    missing = [p for p in required_paths if not (root / p).exists()]
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        ).strip()
        git_clean = dirty == ""
    except Exception:
        git_clean = False
    return {"ok": not missing and git_clean, "missing": missing, "git_clean": git_clean}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--strict", action="store_true", help="exit 1 if final deliverables are missing")
    args = ap.parse_args(argv)

    res = {
        "split_integrity": check_split_integrity(ROOT),
        "document_consistency": check_document_consistency(ROOT),
        "makefile": check_makefile_targets(ROOT),
        "deliverables": check_deliverables(ROOT),
    }
    print(json.dumps(res, indent=2))
    core_ok = res["split_integrity"]["ok"] and res["document_consistency"]["ok"] and res["makefile"]["ok"]
    if not core_ok:
        return 1
    if args.strict and not res["deliverables"]["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
