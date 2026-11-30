"""Count the Enron corpus and pick the most active mailboxes.

    python -m orgmemory.ingest.enron_stats --maildir data/raw/enron/maildir --top 30
    python -m orgmemory.ingest.enron_stats --csv /kaggle/input/<dataset>/emails.csv --top 30

Writes to --out (default results/enron_stats):
    summary.json        corpus-level counts
    users.csv           one row per mailbox
    top_users.md        table to paste into DATA.md
    selected_users.txt  the top-N mailbox ids, one per line (input for the next ingest step)

"Most active" = most unique messages in the mailbox's own sent folders; ties broken by
all unique messages in the mailbox, then by name.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from orgmemory.ingest.enron import EnronMessage, iter_csv, iter_maildir, normalize_subject

PLAUSIBLE_YEARS = range(1997, 2003)  # corpus period; anything else is a broken Date header
SELECTION_RULE = "unique messages in own sent folders, then all unique messages, then name"


@dataclass
class UserStats:
    user: str
    files: int = 0
    unique: int = 0
    sent_unique: int = 0
    replies_sent: int = 0
    first: str = ""
    last: str = ""
    seen: set[bytes] = field(default_factory=set, repr=False)
    sent_seen: set[bytes] = field(default_factory=set, repr=False)

    def row(self) -> dict[str, object]:
        return {
            "user": self.user,
            "sent_unique": self.sent_unique,
            "replies_sent": self.replies_sent,
            "unique": self.unique,
            "files": self.files,
            "first": self.first,
            "last": self.last,
        }


def rank(users: Iterable[UserStats]) -> list[UserStats]:
    return sorted(users, key=lambda u: (-u.sent_unique, -u.unique, u.user))


def collect(
    messages: Iterable[EnronMessage], top: int, progress_every: int = 0
) -> tuple[dict, list[UserStats]]:
    users: dict[str, UserStats] = {}
    seen: set[bytes] = set()
    years: Counter[str] = Counter()
    subjects: Counter[str] = Counter()
    n = Counter()

    for m in messages:
        n["files"] += 1
        if progress_every and n["files"] % progress_every == 0:
            print(f"  ... {n['files']:,} files", file=sys.stderr)

        u = users.setdefault(m.user, UserStats(m.user))
        u.files += 1
        key = m.content_key()

        if key not in u.seen:
            u.seen.add(key)
            u.unique += 1
            if m.date is not None and m.date.year in PLAUSIBLE_YEARS:
                day = m.date.date().isoformat()
                u.first = min(u.first or day, day)
                u.last = max(u.last, day)
        if m.is_sent and key not in u.sent_seen:
            u.sent_seen.add(key)
            u.sent_unique += 1
            u.replies_sent += m.is_reply

        if key in seen:
            continue
        seen.add(key)
        n["unique"] += 1
        if m.date is None:
            n["no_date"] += 1
            years["none"] += 1
        else:
            years[str(m.date.year)] += 1
            n["date_outliers"] += m.date.year not in PLAUSIBLE_YEARS
        n["reply_subject"] += m.is_reply
        n["quoted_text"] += m.has_quoted_text
        subject = normalize_subject(m.subject)
        if subject:
            subjects[subject] += 1
        else:
            n["empty_subject"] += 1

    ranked = rank(users.values())
    selected = ranked[:top]
    selected_union: set[bytes] = set().union(*(u.seen for u in selected)) if selected else set()
    repeated = [c for c in subjects.values() if c >= 2]

    summary = {
        "files": n["files"],
        "unique_messages": n["unique"],
        "duplicate_copies": n["files"] - n["unique"],
        "mailboxes": len(users),
        "no_date": n["no_date"],
        "date_outliers": n["date_outliers"],
        "messages_per_year": dict(sorted(years.items())),
        "reply_subject": n["reply_subject"],
        "with_quoted_text": n["quoted_text"],
        "empty_subject": n["empty_subject"],
        "subjects_seen_2plus": len(repeated),
        "messages_in_subjects_2plus": sum(repeated),
        "most_common_subjects": subjects.most_common(15),
        "top_n": top,
        "selection_rule": SELECTION_RULE,
        "selected_users": [u.user for u in selected],
        "selected_unique_messages": len(selected_union),
    }
    return summary, ranked


def write_outputs(summary: dict, ranked: list[UserStats], out: Path, source: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    summary = {"source": source, **summary}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    with open(out / "users.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ranked[0].row()) if ranked else ["user"])
        writer.writeheader()
        writer.writerows(u.row() for u in ranked)

    top = summary["top_n"]
    lines = [
        "| # | Mailbox | Sent (unique) | Replies sent | All unique | Files | First | Last |",
        "|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for i, u in enumerate(ranked[:top], 1):
        lines.append(
            f"| {i} | {u.user} | {u.sent_unique:,} | {u.replies_sent:,} | {u.unique:,} | {u.files:,} "
            f"| {u.first} | {u.last} |"
        )
    lines += [
        "",
        f"Source: `{source}`. Selection: top {top} by {summary['selection_rule']}.",
        f"Corpus: {summary['files']:,} files, {summary['unique_messages']:,} unique messages, "
        f"{summary['mailboxes']} mailboxes. Selected mailboxes hold "
        f"{summary['selected_unique_messages']:,} unique messages.",
    ]
    (out / "top_users.md").write_text("\n".join(lines) + "\n")
    (out / "selected_users.txt").write_text("".join(f"{u}\n" for u in summary["selected_users"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Count the Enron corpus and pick the most active mailboxes.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--maildir", type=Path, help="extracted maildir/ (or its parent)")
    src.add_argument("--csv", type=Path, help="Kaggle emails.csv mirror")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("results/enron_stats"))
    parser.add_argument("--limit", type=int, default=None, help="read only the first N files (smoke test)")
    args = parser.parse_args(argv)

    if args.maildir:
        messages, source = iter_maildir(args.maildir, args.limit), f"maildir:{args.maildir.as_posix()}"
    else:
        messages, source = iter_csv(args.csv, args.limit), f"csv:{args.csv.as_posix()}"
    if args.limit:
        source += f" (first {args.limit} files)"

    summary, ranked = collect(messages, args.top, progress_every=50_000)
    write_outputs(summary, ranked, args.out, source)

    print(
        f"{summary['files']:,} files -> {summary['unique_messages']:,} unique messages, "
        f"{summary['mailboxes']} mailboxes; top {args.top} hold {summary['selected_unique_messages']:,}."
    )
    print(f"Wrote {args.out}/summary.json, users.csv, top_users.md, selected_users.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
