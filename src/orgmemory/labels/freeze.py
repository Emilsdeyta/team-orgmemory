"""Merge the question drafts into the frozen dev / test / trap files (issue #10).

    python -m orgmemory.labels.freeze --human-written eldar --human-written emil
    python -m orgmemory.labels.freeze --out-dir data/interim/candidate_sets --allow-unconfirmed

Reads ``questions/drafts/*.jsonl`` and writes ``dev.jsonl`` (val items), ``test.jsonl`` (test items),
``traps.jsonl``, ``SHA256SUMS`` and ``freeze_counts.json``. Every verified item is kept: the targets of
docs/ANNOTATION.md §1 are minimums, and shortfalls are reported, never filled.

Provenance gate (docs/ANNOTATION.md §2, rule 3):
  * ``llm-drafted`` without ``verified by <name>`` never enters a frozen file;
  * an item with no marker claims to be written by its author. A script cannot know that, so each such
    author has to be named with ``--human-written`` after they confirmed it.
``--allow-unconfirmed`` skips the second check for a *candidate* set (to build the leakage guard early);
it refuses to write into ``questions/``.

The validator reads ``questions/`` recursively and rejects a qid that occurs twice, so the freeze commit
moves the drafts out: ``git mv questions/drafts annotation/drafts``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from orgmemory.labels.eval_items import load_splits, validate_file

TARGETS = {
    "dev": {"standard": 20, "changed": 20, "unanswerable": 10},
    "test": {"standard": 110, "changed": 100, "unanswerable": 40},
    "traps": {"trap": 40},
}
_VERIFIED = re.compile(r"^llm-drafted; verified by \S+")


class FreezeError(ValueError):
    """The drafts may not be frozen yet."""


def provenance(row: dict[str, Any]) -> str:
    """``llm_verified`` | ``llm_unverified`` | ``unmarked``, from the item's notes."""
    notes = (row.get("notes") or "").strip()
    if not notes.lower().startswith("llm-drafted"):
        return "unmarked"
    return "llm_verified" if _VERIFIED.match(notes) else "llm_unverified"


def target_set(row: dict[str, Any]) -> str:
    if row["qtype"] == "trap":
        return "traps"
    return "dev" if row["split"] == "val" else "test"


def merge_drafts(
    rows: Iterable[dict[str, Any]],
    *,
    human_written: Iterable[str] = (),
    allow_unconfirmed: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """The three sets, each sorted by qid. Raises FreezeError if the provenance gate fails."""
    confirmed = {a.lower() for a in human_written}
    sets: dict[str, list[dict[str, Any]]] = {name: [] for name in TARGETS}
    unverified: list[str] = []
    unconfirmed: Counter[str] = Counter()
    seen: set[str] = set()
    duplicates: list[str] = []
    for row in rows:
        if row["qid"] in seen:
            duplicates.append(row["qid"])
        seen.add(row["qid"])
        kind = provenance(row)
        author = str(row.get("author") or "unknown").lower()
        if kind == "llm_unverified":
            unverified.append(row["qid"])
        elif kind == "unmarked" and author not in confirmed:
            unconfirmed[author] += 1
        sets[target_set(row)].append(row)

    problems = []
    if duplicates:
        problems.append(f"duplicate qids: {sorted(duplicates)[:5]}")
    if unverified:
        problems.append(
            f"{len(unverified)} llm-drafted items are not verified, e.g. {sorted(unverified)[:5]}"
        )
    if unconfirmed and not allow_unconfirmed:
        detail = ", ".join(f"{a}: {n}" for a, n in sorted(unconfirmed.items()))
        problems.append(
            f"items with no llm-drafted marker and no confirmation from their author ({detail}); "
            "ask them, then pass --human-written NAME or fix the notes"
        )
    if problems:
        raise FreezeError("; ".join(problems))
    return {name: sorted(items, key=lambda r: r["qid"]) for name, items in sets.items()}


def freeze_counts(sets: dict[str, Sequence[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, rows in sets.items():
        types = Counter(r["qtype"] for r in rows)
        by_source: dict[str, Counter[str]] = defaultdict(Counter)
        for r in rows:
            by_source[str(r.get("author") or "unknown").lower()][provenance(r)] += 1
        out[name] = {
            "total": len(rows),
            "by_type": dict(sorted(types.items())),
            "below_target": {t: n - types[t] for t, n in TARGETS[name].items() if types[t] < n},
            "llm_drafted": sum(provenance(r) != "unmarked" for r in rows),
            "by_author": {a: dict(sorted(c.items())) for a, c in sorted(by_source.items())},
            "by_department": dict(sorted(Counter(r.get("department") or "-" for r in rows).items())),
        }
    return out


def write_sets(sets: dict[str, Sequence[dict[str, Any]]], out_dir: Path) -> dict[str, str]:
    """Write the JSONL files and SHA256SUMS; returns file name -> sha256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sums = {}
    for name, rows in sets.items():
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        (out_dir / f"{name}.jsonl").write_bytes(data)
        sums[f"{name}.jsonl"] = hashlib.sha256(data).hexdigest()
    text = "".join(f"{digest}  {fname}\n" for fname, digest in sorted(sums.items()))
    (out_dir / "SHA256SUMS").write_text(text, encoding="utf-8", newline="\n")
    return sums


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drafts", default="questions/drafts")
    ap.add_argument("--out-dir", default="questions")
    ap.add_argument("--human-written", action="append", default=[], metavar="AUTHOR")
    ap.add_argument("--allow-unconfirmed", action="store_true", help="candidate set only")
    ap.add_argument("--splits", default="splits/enron_groups.csv.gz")
    args = ap.parse_args(argv)

    drafts, out_dir = Path(args.drafts), Path(args.out_dir)
    if args.allow_unconfirmed and Path("questions").resolve() in (
        out_dir.resolve(),
        *out_dir.resolve().parents,
    ):
        ap.error("--allow-unconfirmed builds a candidate set; give an --out-dir outside questions/")
    files = sorted(drafts.glob("*.jsonl"))
    if not files:
        ap.error(f"no draft files in {drafts}")

    splits = load_splits(args.splits)
    rows: list[dict[str, Any]] = []
    for path in files:
        report = validate_file(path, group_splits=splits)
        if not report.ok:
            print(f"ERROR: {path} failed validation: {'; '.join(report.errors)}")
            return 1
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    try:
        sets = merge_drafts(rows, human_written=args.human_written, allow_unconfirmed=args.allow_unconfirmed)
    except FreezeError as exc:
        print(f"NOT FROZEN: {exc}")
        return 1
    counts = {"confirmed": not args.allow_unconfirmed, "sets": freeze_counts(sets)}
    counts["sha256"] = write_sets(sets, out_dir)
    (out_dir / "freeze_counts.json").write_text(
        json.dumps(counts, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
