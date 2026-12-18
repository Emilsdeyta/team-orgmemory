"""Build presentation.pdf and contribution_report.pdf from the Markdown sources (#30).

    python scripts/build_pdfs.py
    python scripts/build_pdfs.py --out-dir data/interim/pdf_test

By default this writes ``presentation/presentation.pdf`` (from ``presentation/slides_*.md``)
and ``contribution_report.pdf`` (from ``report/contribution_*.md``). The renderer uses ReportLab
with a Unicode TTF font when one is available, and supports headings, paragraphs, lists, tables,
block quotes, code fences, and inline emphasis/code/links.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

_REPORTLAB_IMPORT_ERROR: ModuleNotFoundError | None = None
try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        HRFlowable,
        PageBreak,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
except ModuleNotFoundError as exc:
    _REPORTLAB_IMPORT_ERROR = exc


def _require_reportlab() -> None:
    if _REPORTLAB_IMPORT_ERROR is not None:
        raise RuntimeError(
            "reportlab is required to build PDFs; install requirements-dev.txt "
            "(reportlab==5.0.1)"
        ) from _REPORTLAB_IMPORT_ERROR

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLIDES_DIR = ROOT / "presentation"
DEFAULT_REPORT_DIR = ROOT / "report"
DEFAULT_SLIDES_OUT = ROOT / "presentation" / "presentation.pdf"
DEFAULT_CONTRIBUTION_OUT = ROOT / "contribution_report.pdf"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
_HR_RE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\n]+)\)")
_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")


def _font_candidates() -> list[tuple[Path, Path, Path, Path]]:
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    return [
        (
            windows / "arial.ttf",
            windows / "arialbd.ttf",
            windows / "ariali.ttf",
            windows / "arialbi.ttf",
        ),
        (
            windows / "segoeui.ttf",
            windows / "segoeuib.ttf",
            windows / "segoeuii.ttf",
            windows / "segoeuiz.ttf",
        ),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
        ),
        (
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"),
        ),
        (
            Path("/Library/Fonts/Arial.ttf"),
            Path("/Library/Fonts/Arial Bold.ttf"),
            Path("/Library/Fonts/Arial Italic.ttf"),
            Path("/Library/Fonts/Arial Bold Italic.ttf"),
        ),
    ]


def ensure_fonts() -> tuple[str, str, str, str, str]:
    """Register Unicode TTF fonts when present; return (regular, bold, italic, bolditalic, mono)."""
    _require_reportlab()
    registered = set(pdfmetrics.getRegisteredFontNames())
    if "OrgMemorySans" in registered:
        return (
            "OrgMemorySans",
            "OrgMemorySans-Bold",
            "OrgMemorySans-Italic",
            "OrgMemorySans-BoldItalic",
            "OrgMemoryMono",
        )
    for regular, bold, italic, bolditalic in _font_candidates():
        if not regular.is_file():
            continue
        bold_path = bold if bold.is_file() else regular
        italic_path = italic if italic.is_file() else regular
        bolditalic_path = bolditalic if bolditalic.is_file() else bold_path
        pdfmetrics.registerFont(TTFont("OrgMemorySans", str(regular)))
        pdfmetrics.registerFont(TTFont("OrgMemorySans-Bold", str(bold_path)))
        pdfmetrics.registerFont(TTFont("OrgMemorySans-Italic", str(italic_path)))
        pdfmetrics.registerFont(TTFont("OrgMemorySans-BoldItalic", str(bolditalic_path)))
        pdfmetrics.registerFontFamily(
            "OrgMemorySans",
            normal="OrgMemorySans",
            bold="OrgMemorySans-Bold",
            italic="OrgMemorySans-Italic",
            boldItalic="OrgMemorySans-BoldItalic",
        )
        mono_candidates = (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
            regular.parent / "consola.ttf",
            regular.parent / "DejaVuSansMono.ttf",
        )
        mono_name = "Courier"
        for mono in mono_candidates:
            if mono.is_file():
                pdfmetrics.registerFont(TTFont("OrgMemoryMono", str(mono)))
                mono_name = "OrgMemoryMono"
                break
        return (
            "OrgMemorySans",
            "OrgMemorySans-Bold",
            "OrgMemorySans-Italic",
            "OrgMemorySans-BoldItalic",
            mono_name,
        )
    return ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique", "Courier")


def build_styles(
    fonts: tuple[str, str, str, str, str],
) -> dict[str, ParagraphStyle]:
    _require_reportlab()
    regular, bold, italic, _bolditalic, mono = fonts
    base = ParagraphStyle(
        "Body",
        fontName=regular,
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1d1f23"),
        spaceAfter=5,
    )
    return {
        "title": ParagraphStyle(
            "DocTitle",
            fontName=bold,
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#111111"),
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "Heading1",
            fontName=bold,
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#111111"),
            spaceBefore=6,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "Heading2",
            fontName=bold,
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#1f2937"),
            spaceBefore=9,
            spaceAfter=4,
        ),
        "h3": ParagraphStyle(
            "Heading3",
            fontName=bold,
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#1f2937"),
            spaceBefore=6,
            spaceAfter=3,
        ),
        "body": base,
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base,
            leftIndent=14,
            bulletIndent=3,
            spaceAfter=3,
        ),
        "numbered": ParagraphStyle(
            "Numbered",
            parent=base,
            leftIndent=18,
            bulletIndent=3,
            spaceAfter=3,
        ),
        "quote": ParagraphStyle(
            "Quote",
            parent=base,
            fontName=italic,
            leftIndent=12,
            textColor=colors.HexColor("#4b5563"),
        ),
        "code": ParagraphStyle(
            "Code",
            fontName=mono,
            fontSize=7.8,
            leading=10.2,
            textColor=colors.HexColor("#111827"),
            backColor=colors.HexColor("#f3f4f6"),
            borderWidth=0.4,
            borderColor=colors.HexColor("#d1d5db"),
            borderPadding=4,
            spaceAfter=5,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            fontName=bold,
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#111827"),
        ),
        "table_left": ParagraphStyle(
            "TableLeft",
            fontName=regular,
            fontSize=8,
            leading=10,
            alignment=TA_LEFT,
        ),
        "table_right": ParagraphStyle(
            "TableRight",
            fontName=regular,
            fontSize=8,
            leading=10,
            alignment=TA_RIGHT,
        ),
        "table_center": ParagraphStyle(
            "TableCenter",
            fontName=regular,
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
        ),
    }


def _inline(text: str, mono_font: str) -> str:
    """Convert lightweight Markdown inline markup into ReportLab paragraph XML."""
    placeholders: dict[str, str] = {}

    def _save_code(match: re.Match[str]) -> str:
        key = f"@@OMCODE{len(placeholders)}@@"
        body = html.escape(match.group(1), quote=False)
        placeholders[key] = f'<font name="{mono_font}">{body}</font>'
        return key

    def _save_link(match: re.Match[str]) -> str:
        key = f"@@OMLINK{len(placeholders)}@@"
        href = html.escape(match.group(2).strip(), quote=True)
        label = html.escape(match.group(1).strip(), quote=False)
        placeholders[key] = f'<link href="{href}" color="#1d4ed8">{label}</link>'
        return key

    text = _CODE_RE.sub(_save_code, text)
    text = _LINK_RE.sub(_save_link, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<i>\1</i>", text)
    for key, value in placeholders.items():
        text = text.replace(key, value)
    return text


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    cells: list[str] = []
    buffer: list[str] = []
    i = 0
    while i < len(stripped):
        ch = stripped[i]
        if ch == "\\" and i + 1 < len(stripped) and stripped[i + 1] == "|":
            buffer.append("|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(buffer).strip())
            buffer = []
            i += 1
            continue
        buffer.append(ch)
        i += 1
    cells.append("".join(buffer).strip())
    return cells


def _is_separator(cells: Sequence[str]) -> bool:
    return bool(cells) and all(_SEP_CELL_RE.match(cell.strip()) for cell in cells)


def _plain_len(text: str) -> int:
    return len(re.sub(r"[*_`#\[\]()|\\]", "", text))


def _build_table(
    lines: Sequence[str],
    styles: dict[str, ParagraphStyle],
    content_width: float,
    mono_font: str,
) -> list[object]:
    header = _split_table_row(lines[0])
    alignments = ["left"] * len(header)
    body_start = 1
    if len(lines) > 1:
        maybe_sep = _split_table_row(lines[1])
        if _is_separator(maybe_sep):
            body_start = 2
            for idx, cell in enumerate(maybe_sep[: len(alignments)]):
                cell = cell.strip()
                if cell.endswith(":") and cell.startswith(":"):
                    alignments[idx] = "center"
                elif cell.endswith(":"):
                    alignments[idx] = "right"
                else:
                    alignments[idx] = "left"
    raw_rows = [header]
    for line in lines[body_start:]:
        cells = _split_table_row(line)
        if len(cells) < len(header):
            cells += [""] * (len(header) - len(cells))
        raw_rows.append(cells[: len(header)])

    data: list[list[Paragraph]] = []
    for row_idx, row in enumerate(raw_rows):
        out_row: list[Paragraph] = []
        for col_idx, cell in enumerate(row):
            if row_idx == 0:
                style = styles["table_header"]
            else:
                style = styles[f"table_{alignments[col_idx]}"]
            out_row.append(Paragraph(_inline(cell, mono_font), style))
        data.append(out_row)

    weights = []
    for col_idx in range(len(header)):
        longest = max((_plain_len(row[col_idx]) for row in raw_rows), default=6)
        weights.append(max(6, longest))
    n_cols = len(header)
    min_width = min(28.0, content_width / n_cols)
    remaining = content_width - min_width * n_cols
    total_weight = sum(weights) or 1
    widths = [min_width + remaining * weight / total_weight for weight in weights]
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    return [table, Spacer(1, 5)]


def _indented_style(
    styles: dict[str, ParagraphStyle],
    key: str,
    indent: int,
    cache: dict[tuple[str, int], ParagraphStyle],
) -> ParagraphStyle:
    cache_key = (key, indent)
    if cache_key not in cache:
        base = styles[key]
        cache[cache_key] = ParagraphStyle(
            f"{base.name}-{indent}",
            parent=base,
            leftIndent=base.leftIndent + indent * 12,
            bulletIndent=base.bulletIndent + indent * 12,
        )
    return cache[cache_key]


def markdown_to_flowables(
    text: str,
    styles: dict[str, ParagraphStyle],
    content_width: float,
    mono_font: str,
    *,
    page_break_on_h2: bool = False,
) -> list[object]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    story: list[object] = []
    paragraph_lines: list[str] = []
    indent_cache: dict[tuple[str, int], ParagraphStyle] = {}

    def flush_paragraph() -> None:
        if not paragraph_lines:
            return
        joined = " ".join(part.strip() for part in paragraph_lines if part.strip())
        paragraph_lines.clear()
        if joined:
            story.append(Paragraph(_inline(joined, mono_font), styles["body"]))

    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            story.append(Preformatted("\n".join(code_lines), styles["code"]))
            story.append(Spacer(1, 4))
            continue
        if not stripped:
            flush_paragraph()
            i += 1
            continue
        heading = _HEADING_RE.match(raw)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            if level == 2 and page_break_on_h2 and story:
                story.append(PageBreak())
            if level == 1:
                style = styles["title"]
            elif level == 2:
                style = styles["h1"]
            elif level == 3:
                style = styles["h2"]
            else:
                style = styles["h3"]
            story.append(Paragraph(_inline(title, mono_font), style))
            i += 1
            continue
        if _HR_RE.match(stripped):
            flush_paragraph()
            story.append(Spacer(1, 3))
            story.append(
                HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1"))
            )
            story.append(Spacer(1, 3))
            i += 1
            continue
        if stripped.startswith(">"):
            flush_paragraph()
            quote_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip()[1:].lstrip())
                i += 1
            story.append(
                Paragraph(_inline(" ".join(quote_lines), mono_font), styles["quote"])
            )
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            table_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            if len(table_lines) >= 2 and _is_separator(_split_table_row(table_lines[1])):
                story.extend(_build_table(table_lines, styles, content_width, mono_font))
            else:
                for table_line in table_lines:
                    story.append(Paragraph(_inline(table_line, mono_font), styles["body"]))
            continue
        bullet = _BULLET_RE.match(raw)
        if bullet:
            flush_paragraph()
            indent = len(bullet.group(1).replace("\t", "    ")) // 2
            style = _indented_style(styles, "bullet", indent, indent_cache)
            marker = "•" if indent == 0 else "–"
            story.append(
                Paragraph(
                    _inline(bullet.group(2).strip(), mono_font), style, bulletText=marker
                )
            )
            i += 1
            continue
        numbered = _NUMBERED_RE.match(raw)
        if numbered:
            flush_paragraph()
            indent = len(numbered.group(1).replace("\t", "    ")) // 2
            style = _indented_style(styles, "numbered", indent, indent_cache)
            story.append(
                Paragraph(
                    _inline(numbered.group(3).strip(), mono_font),
                    style,
                    bulletText=f"{numbered.group(2)}.",
                )
            )
            i += 1
            continue
        paragraph_lines.append(stripped)
        i += 1

    flush_paragraph()
    return story


def build_pdf(
    markdown_texts: Sequence[str],
    out_path: str | Path,
    *,
    page_break_on_h2: bool = False,
) -> Path:
    _require_reportlab()
    fonts = ensure_fonts()
    styles = build_styles(fonts)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    margin = 17 * mm
    page_width, page_height = A4
    content_width = page_width - 2 * margin
    doc = SimpleDocTemplate(
        str(target),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=target.stem,
        author="OrgMemory team",
    )
    story: list[object] = []
    for idx, text in enumerate(markdown_texts):
        if idx > 0:
            story.append(PageBreak())
        story.extend(
            markdown_to_flowables(
                text,
                styles,
                content_width,
                fonts[4],
                page_break_on_h2=page_break_on_h2,
            )
        )
    if not story:
        story.append(Paragraph("OrgMemory", styles["title"]))
    doc.build(story)
    return target


def _sources(directory: str | Path, pattern: str) -> list[Path]:
    files = sorted(Path(directory).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no Markdown sources matching {pattern!r} in {directory}")
    return files


def build_presentation(slides_dir: str | Path, out_path: str | Path) -> tuple[Path, int]:
    files = _sources(slides_dir, "slides_*.md")
    texts = [path.read_text(encoding="utf-8") for path in files]
    return build_pdf(texts, out_path, page_break_on_h2=True), len(files)


def build_contribution(report_dir: str | Path, out_path: str | Path) -> tuple[Path, int]:
    files = _sources(report_dir, "contribution_*.md")
    texts = [path.read_text(encoding="utf-8") for path in files]
    return build_pdf(texts, out_path, page_break_on_h2=False), len(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slides-dir", default=str(DEFAULT_SLIDES_DIR))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--slides-out", default=None)
    parser.add_argument("--contribution-out", default=None)
    parser.add_argument(
        "--out-dir",
        default=None,
        help="directory for presentation.pdf and contribution_report.pdf",
    )
    parser.add_argument(
        "--only",
        choices=("all", "slides", "contribution"),
        default="all",
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else None
    if args.slides_out:
        slides_out = Path(args.slides_out)
    elif out_dir is not None:
        slides_out = out_dir / "presentation.pdf"
    else:
        slides_out = DEFAULT_SLIDES_OUT
    if args.contribution_out:
        contribution_out = Path(args.contribution_out)
    elif out_dir is not None:
        contribution_out = out_dir / "contribution_report.pdf"
    else:
        contribution_out = DEFAULT_CONTRIBUTION_OUT

    result: dict[str, object] = {}
    if args.only in ("all", "slides"):
        path, count = build_presentation(args.slides_dir, slides_out)
        result["presentation_pdf"] = str(path)
        result["slide_files"] = count
    if args.only in ("all", "contribution"):
        path, count = build_contribution(args.report_dir, contribution_out)
        result["contribution_pdf"] = str(path)
        result["contribution_files"] = count
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
