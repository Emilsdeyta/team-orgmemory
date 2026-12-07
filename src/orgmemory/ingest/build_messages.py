"""Build ``data/interim/messages.jsonl`` with thread, split, and access metadata (#1, #32).

    python -m orgmemory.ingest.build_messages

Joins:
  * ``data/interim/clean.parquet``     (cleaned Enron messages from #1)
  * ``data/interim/threads.parquet``   (thread_id, group_id from #2)
  * ``splits/enron_groups.csv.gz``     (frozen group -> split from #3)
  * ``configs/org.yaml``               (mailbox -> department, default-deny visibility from #32)

Writes ``data/interim/messages.jsonl`` in the ``orgmemory.store`` JSONL format.
"""

from __future__ import annotations

import argparse
import gzip
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from orgmemory.access import OrgPolicy, load_org_policy
from orgmemory.schemas import Message, Split
from orgmemory.store import write_jsonl


def _load_splits(path: str | Path) -> dict[str, str]:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", newline="") as f:
        df = pd.read_csv(f, usecols=["group_id", "split"], dtype=str)
    return dict(zip(df["group_id"], df["split"], strict=True))


def _as_utc(value: Any) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        raise ValueError(f"cannot convert {value!r} to UTC datetime")
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    return tuple(str(x).strip().lower() for x in value if str(x).strip())


def build_message(
    row: Mapping[str, Any],
    *,
    thread_id: str,
    group_id: str,
    split: Split,
    policy: OrgPolicy,
    tenant: str = "enron",
) -> Message:
    """Convert one cleaned Enron row plus thread/split/access policy into a ``schemas.Message``."""
    sender = str(row.get("sender") or "").strip().lower()
    recipients = _str_tuple(row.get("to")) + _str_tuple(row.get("cc"))
    raw_mbs = row.get("mailboxes")
    mailboxes = [str(m).strip() for m in (() if raw_mbs is None else raw_mbs) if str(m).strip()]

    return Message(
        doc_id=str(row["doc_id"]),
        tenant=tenant,
        source="email",
        date=_as_utc(row["date"]),
        sender=sender,
        recipients=recipients,
        subject=str(row.get("subject") or ""),
        body=str(row.get("body") or ""),
        thread_id=thread_id,
        group_id=group_id,
        split=split,
        participants=policy.message_participants(sender, recipients),
        departments=policy.message_departments(mailboxes),
        visibility=policy.message_visibility("email"),
    )


def build_messages(
    clean_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    policy: OrgPolicy,
    *,
    tenant: str = "enron",
) -> Iterable[Message]:
    """Yield ``Message`` records aligned with ``threads_df`` and frozen ``group_splits``."""
    thread_lookup = threads_df.set_index("doc_id")[["thread_id", "group_id"]].to_dict("index")
    for row in clean_df.to_dict("records"):
        doc_id = str(row["doc_id"])
        link = thread_lookup.get(doc_id)
        if link is None:
            raise KeyError(f"{doc_id}: missing from threads table")
        group_id = str(link["group_id"])
        split = group_splits.get(group_id)
        if split not in ("train", "val", "test"):
            raise KeyError(f"{doc_id}: group_id {group_id!r} missing or invalid in splits ({split!r})")
        yield build_message(
            row,
            thread_id=str(link["thread_id"]),
            group_id=group_id,
            split=split,  # type: ignore[arg-type]
            policy=policy,
            tenant=tenant,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clean", default="data/interim/clean.parquet")
    ap.add_argument("--threads", default="data/interim/threads.parquet")
    ap.add_argument("--splits", default="splits/enron_groups.csv.gz")
    ap.add_argument("--org", default="configs/org.yaml")
    ap.add_argument("--tenant", default="enron")
    ap.add_argument("--out", default="data/interim/messages.jsonl")
    args = ap.parse_args(argv)

    clean_df = pd.read_parquet(
        args.clean, columns=["doc_id", "date", "sender", "to", "cc", "subject", "body", "mailboxes"]
    )
    threads_df = pd.read_parquet(args.threads, columns=["doc_id", "thread_id", "group_id"])
    group_splits = _load_splits(args.splits)
    policy = load_org_policy(args.org)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    messages = list(build_messages(clean_df, threads_df, group_splits, policy, tenant=args.tenant))
    write_jsonl(messages, out_path)
    print(f"Wrote {len(messages)} messages -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
