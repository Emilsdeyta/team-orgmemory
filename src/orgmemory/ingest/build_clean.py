"""Build the cleaned, deduplicated Enron table for the selected mailboxes (issue #1).

    python -m orgmemory.ingest.build_clean --tar data/raw/enron/enron_mail_20150507.tar.gz
    python -m orgmemory.ingest.build_clean --maildir data/raw/enron/maildir

Reads the archive once, keeps the mailboxes in ``results/enron_stats/selected_users.txt``,
deduplicates by ``doc_id``, cleans every unique message (``ingest.clean``) and writes

  * ``data/interim/clean.parquet``: one row per kept message (input of thread linking, #2)
  * ``results/enron_stats/clean_counts.json``: every drop rule with its count (copied into DATA.md)

Thread, group, split and departments are added later (#2, #3, access); this table has none of them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from orgmemory.ingest.clean import clean_body, drop_reason
from orgmemory.ingest.enron import SENT_FOLDERS, EnronMessage, normalize_path, parse_message


def to_utc(d: datetime) -> datetime:
    """A "-0000" Date header parses as naive: it means UTC, not the machine's local time."""
    return d.replace(tzinfo=UTC) if d.tzinfo is None else d.astimezone(UTC)


def read_selected(path: str | Path) -> frozenset[str]:
    users = {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}
    if not users:
        raise ValueError(f"no mailboxes in {path}")
    return frozenset(users)


def iter_tar(path: str | Path, users: frozenset[str]) -> Iterator[tuple[str, str]]:
    """(relative path, raw text) for the files of ``users``; other mailboxes are skipped unparsed."""
    with tarfile.open(path, "r:gz") as tf:
        for ti in tf:
            if not ti.isfile() or not ti.name.startswith("maildir/"):
                continue
            rel = ti.name[len("maildir/") :]
            if rel.split("/", 1)[0] in users:
                yield rel, tf.extractfile(ti).read().decode("utf-8", errors="replace")


def iter_dir(root: str | Path, users: frozenset[str]) -> Iterator[tuple[str, str]]:
    base = Path(root)
    if (base / "maildir").is_dir():
        base = base / "maildir"
    for user in sorted(users):
        for p in sorted(q for q in (base / user).rglob("*") if q.is_file()):
            yield p.relative_to(base).as_posix(), p.read_bytes().decode("utf-8", errors="replace")


# Mailbox folders that hold more than one person's mail and cannot be told apart. scott-s: two people
# shared susan.scott@enron.com; the 1999-2000 Lotus Notes folders mix an ENA trader's mail with an
# ETS pipeline lawyer's (privileged) mail, the 2001-2002 Outlook folders are the trader's only.
# Copies in these folders are ignored; a message no other folder holds leaves the corpus.
SHARED_FOLDERS = {"scott-s": frozenset({"_sent_mail", "all_documents", "discussion_threads", "notes_inbox"})}


def build(items: Iterable[tuple[str, str]]) -> tuple[list[dict], dict, dict]:
    """Deduplicate, clean and filter.

    Returns (rows sorted by date then doc_id, counts, owner addresses with their evidence).
    """
    first: dict[str, EnronMessage] = {}
    mailboxes: dict[str, set[str]] = {}
    folders: dict[str, set[str]] = {}
    sent_by: dict[str, Counter[str]] = defaultdict(Counter)
    files = 0
    shared: set[str] = set()
    shared_files = 0
    for rel, raw in items:
        files += 1
        m = parse_message(raw, normalize_path(rel))
        if m.folder.lower() in SHARED_FOLDERS.get(m.user, ()):
            shared.add(m.doc_id)
            shared_files += 1
            continue
        if m.folder.lower() in SENT_FOLDERS:
            sent_by[m.user][m.sender] += 1
        did = m.doc_id
        if did not in first:
            first[did] = m
            mailboxes[did], folders[did] = set(), set()
        mailboxes[did].add(m.user)
        folders[did].add(m.folder)

    owners = owner_addresses(sent_by)
    canon = {a: o["address"] for o in owners.values() for a in o["aliases"]}

    def fix(addresses: Iterable[str]) -> list[str]:
        return list(dict.fromkeys(canon.get(a, a) for a in addresses))

    drops: Counter[str] = Counter()
    rows = []
    for did, m in first.items():
        cleaned = clean_body(m.body)
        reason = drop_reason(
            date=m.date, sender=m.sender, subject=m.subject,
            n_recipients=len(set(m.to + m.cc)), own_text=cleaned.own, folders=frozenset(folders[did]),
        )  # fmt: skip
        if reason:
            drops[reason] += 1
            continue
        rows.append(
            {
                "doc_id": did,
                "date": to_utc(m.date),
                "sender": canon.get(m.sender, m.sender),
                "to": fix(m.to),
                "cc": fix(m.cc),
                "subject": m.subject,
                "body": cleaned.own,
                "removed": cleaned.removed,
                "mailboxes": sorted(mailboxes[did]),
                "folders": sorted(folders[did]),
                "path": m.path,
                "aliases": [],
            }
        )
    before = len(rows)
    rows = merge_same_text(rows)
    rows.sort(key=lambda r: (r["date"], r["doc_id"]))
    words = [len(r["body"].split()) for r in rows]
    counts = {
        "files_read": files,
        "unique_messages_all": len(first.keys() | shared),
        "shared_folder_copies_ignored": shared_files,
        "unique_messages": len(first),
        "duplicate_copies": files - shared_files - len(first),
        "dropped_shared_mailbox_only": len(shared - first.keys()),
        "dropped": dict(sorted(drops.items())),
        "same_text_copies_merged": before - len(rows),
        "kept": len(rows),
        "kept_with_removed_text": sum(bool(r["removed"]) for r in rows),
        "kept_per_year": dict(sorted(Counter(str(r["date"].year) for r in rows).items())),
        "own_text_words": sum(words),
        "own_text_words_median": sorted(words)[len(words) // 2] if words else 0,
        "date_range": [str(rows[0]["date"].date()), str(rows[-1]["date"].date())] if rows else None,
        "owner_aliases_rewritten": len(canon),
    }
    return rows, counts, owners


MIN_ALIAS_COUNT = 5


def _last_name(address: str) -> str:
    return next((p for p in reversed(address.split("@")[0].split(".")) if p), "")


def _same_person(mailbox_last: str, address_last: str) -> bool:
    """The mailbox name ends with the address's last name: "stclair" and "carol.clair@" match."""
    return mailbox_last == address_last or (len(address_last) >= 4 and mailbox_last.endswith(address_last))


def owner_addresses(sent_by: dict[str, Counter[str]]) -> dict[str, dict]:
    """Each mailbox owner's addresses, from the senders of their own sent folders.

    Evidence, not a guess: a sent folder holds what its owner sent. An address counts as the owner's
    when it sends at least 5 of those messages AND carries the owner's last name (the mailbox
    "taylor-m" accepts "mark.taylor@", ".taylor@" and "e.taylor@"); assistants who send on the
    owner's behalf ("patti.thompson@" in beck-s) are other people and keep their own address.
    The canonical address is the most frequent "first.last@" form.
    """
    out = {}
    for user, senders in sorted(sent_by.items()):
        last = user.split("-")[0]
        mine = {
            a: n for a, n in senders.items() if n >= MIN_ALIAS_COUNT and _same_person(last, _last_name(a))
        }
        if not mine:
            continue
        full = [a for a in mine if re.match(r"^[a-z]{2,}\.[a-z]{2,}@", a)]
        address = max(full or mine, key=lambda a: (mine[a], a))
        out[user] = {
            "address": address,
            "aliases": sorted(a for a in mine if a != address),
            "sent_counts": dict(sorted(mine.items(), key=lambda kv: -kv[1])),
        }
    return out


MAX_GAP = timedelta(hours=26)
_WS = re.compile(r"\s+")


def merge_same_text(rows: list[dict]) -> list[dict]:
    """Merge copies of one text: same sender, subject and own text, each within 26 hours of the last.

    Two sources of such copies survive ``doc_id`` deduplication (the hash includes the date):
      * the same Date header read in another time zone (17:26, 22:26 and 03:26 UTC for one message);
      * one announcement sent minutes apart to several distribution lists.
    Left in, one text looks like several versions of a decision, and a question about it has several
    correct answers. The sent-folder copy is kept (the author's clock), otherwise the earliest;
    recipients, mailboxes and folders are united (every recipient did receive this exact text) and
    the other doc_ids go to ``aliases`` so a label on any copy still resolves.
    The same text more than 26 hours later (a weekly reminder, a re-send) stays a separate message.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["sender"], r["subject"].strip().lower(), _WS.sub(" ", r["body"]).strip())
        groups[key].append(r)
    out = []
    for group in groups.values():
        group.sort(key=lambda r: (r["date"], r["doc_id"]))
        clusters = [[group[0]]]
        for r in group[1:]:
            if r["date"] - clusters[-1][-1]["date"] <= MAX_GAP:
                clusters[-1].append(r)
            else:
                clusters.append([r])
        for c in clusters:
            keep = next((r for r in c if SENT_FOLDERS & set(r["folders"])), c[0])
            for r in c:
                if r is keep:
                    continue
                keep["aliases"] = sorted({*keep["aliases"], r["doc_id"], *r["aliases"]})
                for col in ("to", "cc"):
                    keep[col] = keep[col] + [a for a in r[col] if a not in keep[col]]
                keep["mailboxes"] = sorted({*keep["mailboxes"], *r["mailboxes"]})
                keep["folders"] = sorted({*keep["folders"], *r["folders"]})
            out.append(keep)
    return out


def write_parquet(rows: list[dict], path: str | Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("doc_id", pa.string()),
            ("date", pa.timestamp("s", tz="UTC")),
            ("sender", pa.string()),
            ("to", pa.list_(pa.string())),
            ("cc", pa.list_(pa.string())),
            ("subject", pa.string()),
            ("body", pa.string()),
            ("removed", pa.string()),
            ("mailboxes", pa.list_(pa.string())),
            ("folders", pa.list_(pa.string())),
            ("path", pa.string()),
            ("aliases", pa.list_(pa.string())),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tar", help="enron_mail_20150507.tar.gz (streamed, nothing extracted)")
    src.add_argument("--maildir", help="extracted maildir folder")
    ap.add_argument("--users", default="results/enron_stats/selected_users.txt")
    ap.add_argument("--out", default="data/interim/clean.parquet")
    ap.add_argument("--counts", default="results/enron_stats/clean_counts.json")
    ap.add_argument("--owners", default="results/enron_stats/owner_addresses.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    users = read_selected(args.users)
    items = iter_tar(args.tar, users) if args.tar else iter_dir(args.maildir, users)
    rows, counts, owners = build(items)
    counts = {"mailboxes": len(users), **counts, "seconds": round(time.time() - t0)}
    write_parquet(rows, args.out)
    Path(args.counts).parent.mkdir(parents=True, exist_ok=True)
    Path(args.counts).write_text(json.dumps(counts, indent=2) + "\n")
    Path(args.owners).write_text(json.dumps(owners, indent=2) + "\n")
    print(json.dumps(counts, indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
