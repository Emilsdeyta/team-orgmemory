"""Tests for the Markdown -> PDF builders used by #30."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_pdfs.py"
_SPEC = importlib.util.spec_from_file_location("build_pdfs", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
bpdf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bpdf)


def test_build_pdfs_from_small_markdown_sources(tmp_path: Path):
    slides = tmp_path / "slides"
    slides.mkdir()
    (slides / "slides_a.md").write_text(
        "# Slides · Test\n\nIntro paragraph with **bold** and `code`.\n\n"
        "## Slide 1 · Ümumi baxış\n\n"
        "- First bullet with *italic* and a [link](https://example.com).\n"
        "  - Nested bullet: Məlumat tapılmadı.\n"
        "- Second bullet.\n\n"
        "| A | B |\n|---|---:|\n| x | 1 |\n\n"
        "```text\nline one\nline two\n```\n",
        encoding="utf-8",
    )
    (slides / "slides_b.md").write_text(
        "# Slides · Test 2\n\n## Slide 2 · Second\n\n> A quoted line.\n\n1. One\n2. Two\n",
        encoding="utf-8",
    )
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    (report_dir / "contribution_a.md").write_text(
        "# Contribution · Test\n\n## 1. Table\n\n"
        "| Issue | Scope |\n|---|---|\n| **#1** | `a \\| b` and C++ & Python |\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "pdf_test"
    rc = bpdf.main(
        [
            "--slides-dir",
            str(slides),
            "--report-dir",
            str(report_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    for name in ("presentation.pdf", "contribution_report.pdf"):
        pdf = out_dir / name
        assert pdf.is_file()
        data = pdf.read_bytes()
        assert data.startswith(b"%PDF-")
        assert len(data) > 1000


def test_build_pdfs_real_repo_sources(tmp_path: Path):
    out_dir = tmp_path / "pdf_test"
    rc = bpdf.main(["--out-dir", str(out_dir)])
    assert rc == 0
    slides_pdf = out_dir / "presentation.pdf"
    contribution_pdf = out_dir / "contribution_report.pdf"
    assert slides_pdf.read_bytes().startswith(b"%PDF-")
    assert contribution_pdf.read_bytes().startswith(b"%PDF-")
    assert slides_pdf.stat().st_size > 20_000
    assert contribution_pdf.stat().st_size > 20_000
