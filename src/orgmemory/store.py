"""The corpus as the pipeline sees it: messages and their chunks, loaded from JSONL.

One JSON object per line with the `schemas.Message` fields; dates are ISO 8601 and sets are lists.
The Data module writes this file; every other module reads it through `Store`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

from orgmemory.schemas import Chunk, Message, Visibility

_VISIBILITY = set(get_args(Visibility))


def _utc(value: str) -> datetime:
    d = datetime.fromisoformat(value)
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)


def message_from_dict(d: dict) -> Message:
    visibility = d.get("visibility") or "private"  # missing metadata means the narrowest visibility
    if visibility not in _VISIBILITY:
        raise ValueError(f"{d.get('doc_id')}: unknown visibility {visibility!r}")
    return Message(
        doc_id=d["doc_id"],
        tenant=d["tenant"],
        source=d["source"],
        date=_utc(d["date"]),
        sender=d["sender"],
        recipients=tuple(d.get("recipients", ())),
        subject=d.get("subject", ""),
        body=d["body"],
        thread_id=d.get("thread_id", d["doc_id"]),
        group_id=d.get("group_id", d["doc_id"]),
        split=d.get("split", "train"),
        participants=frozenset(d.get("participants", ())),
        departments=frozenset(d.get("departments", ())),
        visibility=visibility,
    )


def message_to_dict(m: Message) -> dict:
    d = asdict(m)
    d["date"] = m.date.isoformat()
    for key in ("recipients", "participants", "departments"):
        d[key] = sorted(d[key])
    return d


def write_jsonl(messages: Iterable[Message], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for m in messages:
            f.write(json.dumps(message_to_dict(m), ensure_ascii=False) + "\n")


class Store:
    def __init__(self, messages: Iterable[Message], chunks: Iterable[Chunk] | None = None) -> None:
        self.messages: dict[str, Message] = {m.doc_id: m for m in messages}
        if chunks is None:  # until the Data module chunks the corpus: one chunk per message
            chunks = [
                Chunk(f"{m.doc_id}:0", m.doc_id, f"{m.date:%Y-%m-%d} | {m.sender} | {m.subject}\n{m.body}")
                for m in self.messages.values()
            ]
        self.chunks: list[Chunk] = list(chunks)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> Store:
        with open(path, encoding="utf-8") as f:
            return cls(message_from_dict(json.loads(line)) for line in f if line.strip())

    def __len__(self) -> int:
        return len(self.messages)
