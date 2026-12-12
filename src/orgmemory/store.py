"""The corpus as the pipeline sees it: messages and their chunks, loaded from JSONL.

One JSON object per line with the `schemas.Message` fields; dates are ISO 8601 and sets are lists.
The Data module writes this file; every other module reads it through `Store`.

Chunks (`corpus.chunks`, written by `ingest/chunk.py`, #4) are a second JSONL file with chunk_id,
doc_id and text. Without one, each message is a single chunk (the toy fixtures).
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


def read_chunks(path: str | Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(d["chunk_id"], d["doc_id"], d["text"]) for d in map(json.loads, f) if d]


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
    def from_jsonl(cls, path: str | Path, chunks: str | Path | None = None) -> Store:
        """Messages from `path`; chunks from the `chunks` JSONL if given (it must cover every message)."""
        with open(path, encoding="utf-8") as f:
            messages = [message_from_dict(json.loads(line)) for line in f if line.strip()]
        if chunks is None:
            return cls(messages)
        store = cls(messages, read_chunks(chunks))
        have = {c.doc_id for c in store.chunks}
        missing, extra = store.messages.keys() - have, have - store.messages.keys()
        if missing or extra:
            raise ValueError(
                f"{chunks}: chunks do not match {path} ({len(missing)} messages without a chunk, "
                f"{len(extra)} chunks of unknown messages); rebuild them with `make chunks`"
            )
        return store

    @classmethod
    def from_config(cls, cfg: dict) -> Store:
        """The corpus a config names: `corpus.messages`, and `corpus.chunks` when it is set."""
        corpus = cfg["corpus"]
        chunks = corpus.get("chunks")
        if chunks is not None and not Path(chunks).exists():
            raise FileNotFoundError(f"corpus.chunks {chunks!r} does not exist; run `make chunks`")
        return cls.from_jsonl(corpus["messages"], chunks)

    def __len__(self) -> int:
        return len(self.messages)
