"""Agreement between a person's ticks on a hand-check sheet and stored labels (Cohen's kappa).

The sheets in data/interim/handcheck_*.md carry no labels, so the person checking is blind to them. Tick
the boxes ("[x]") of the items you check, then compare with the labels file:

    python -m orgmemory.eval.agreement --sheet data/interim/handcheck_changes_50.md \
        --labels data/interim/handcheck_changes_50_announcements_labels.csv \
        --question "announces a change" --column announces_change

Items left unticked are skipped, so a partial check works. The same kappa serves the two-annotator
agreement on the question sets (#10).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

_ITEM = re.compile(r"^## (\d+)\.", re.M)
_TICKED = re.compile(r"\[[xX]\]\s*([a-z' ]+?)\s*(?=-?\s*\[|$)")
_NORMAL = {"1": "yes", "0": "no", "yes": "yes", "no": "no", "can't tell": "can't tell"}


def read_sheet(text: str, question: str = "") -> dict[int, str]:
    """Item number -> the ticked answer of ``question`` ("" = the only checkbox line of an item)."""
    answers = {}
    starts = list(_ITEM.finditer(text))
    for k, m in enumerate(starts):
        block = text[m.end() : starts[k + 1].start() if k + 1 < len(starts) else len(text)]
        for line in block.splitlines():
            if "[" not in line or not line.lstrip().startswith("-") or question.lower() not in line.lower():
                continue
            ticked = [t.strip() for t in _TICKED.findall(line)]
            if len(ticked) == 1:
                answers[int(m.group(1))] = _NORMAL.get(ticked[0], ticked[0])
            break
    return answers


def read_labels(path: str, column: str) -> dict[int, str]:
    """Item number (first column) -> label, normalised to yes / no / can't tell."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    first = next(iter(rows[0]))
    return {int(r[first]): _NORMAL.get(r[column].strip().lower(), r[column].strip().lower()) for r in rows}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa of two label lists; 1.0 when both raters use one identical label throughout."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sheet", required=True, help="hand-check sheet with your ticks")
    ap.add_argument("--labels", required=True, help="CSV with the stored labels, item number first")
    ap.add_argument("--column", default="label", help="label column in the CSV")
    ap.add_argument("--question", default="", help="text of the checkbox line, for sheets with two questions")
    args = ap.parse_args(argv)

    mine = read_sheet(Path(args.sheet).read_text(encoding="utf-8"), args.question)
    stored = read_labels(args.labels, args.column)
    items = sorted(k for k in mine if k in stored)
    if not items:
        print("No ticked items found.")
        return 1
    a, b = [mine[k] for k in items], [stored[k] for k in items]
    same = sum(x == y for x, y in zip(a, b, strict=True))
    print(f"items compared: {len(items)}  agree: {same}/{len(items)} = {same / len(items):.0%}  "
          f"kappa: {cohen_kappa(a, b):.2f}")  # fmt: skip
    print("you:   ", dict(Counter(a)), "\nstored:", dict(Counter(b)))
    for k, x, y in zip(items, a, b, strict=True):
        if x != y:
            print(f"  item {k}: you {x}, stored {y}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
