"""A user's inbox by day, a digest of one day, and the feed of change announcements.

Access works as in retrieval (docs/ARCHITECTURE.md §4.1): everything is filtered by the caller's
readable set before it is counted, sorted or paged, so hidden mail changes nothing in a response.
A day whose only mail is hidden looks exactly like a day without mail, and prev/next skip it.

Changes come from the data the graph already uses:
  * `graph.change_candidates` (the change miner, DATA.md "Enron: change candidates"): each
    announcement is the new version, its hints (most similar first) the candidates for the old one;
  * without it (the toy corpus) the version groups: each message of a group after the first is a
    change of the group's earlier messages.
The old version shown is the first readable one; an announcement with no readable earlier version
is left out, so the feed never hints at mail the caller cannot read.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import date, datetime, time, timezone

from orgmemory.schemas import Message
from orgmemory.store import Store

# ----------------------------------------------------------------------------- inbox


def _inbox_index(store: Store, mailbox: str) -> list[Message]:
    """Messages with `mailbox` among the recipients, oldest first (cached on the store)."""
    cache: dict[str, list[Message]] = store.__dict__.setdefault("_inbox_index", {})
    if mailbox not in cache:
        cache[mailbox] = sorted(
            (m for m in store.messages.values() if mailbox in {r.lower() for r in m.recipients}),
            key=lambda m: (m.date, m.doc_id),
        )
    return cache[mailbox]


def _day(m: Message) -> date:
    return m.date.astimezone(timezone.utc).date()


@dataclass
class InboxDay:
    day: date | None
    prev_day: date | None
    next_day: date | None
    messages: list[Message]  # newest first


def inbox_day(store: Store, mailbox: str, readable: frozenset[str], day: date | None = None) -> InboxDay:
    visible = [m for m in _inbox_index(store, mailbox.strip().lower()) if m.doc_id in readable]
    days = sorted({_day(m) for m in visible})
    if day is None:
        if not days:
            return InboxDay(None, None, None, [])
        day = days[-1]  # the latest day with visible mail, not the wall clock
    before, after = bisect.bisect_left(days, day), bisect.bisect_right(days, day)
    prev_day = days[before - 1] if before > 0 else None
    next_day = days[after] if after < len(days) else None
    messages = sorted((m for m in visible if _day(m) == day), key=lambda m: (m.date, m.doc_id), reverse=True)
    return InboxDay(day, prev_day, next_day, messages)


MAX_DIGEST_CHARS = 60_000
MAX_MESSAGE_CHARS = 6_000


def digest_text(messages: list[Message]) -> tuple[str, list[tuple[str, str]]]:
    """One text for the summarizer, oldest message first, and (doc_id, text) for each message used."""
    parts: list[tuple[str, str]] = []
    total = 0
    for m in sorted(messages, key=lambda m: (m.date, m.doc_id)):
        body = " ".join(m.body.split())[:MAX_MESSAGE_CHARS]
        text = f"{m.subject.strip() or '(no subject)'}. {body}"
        if parts and total + len(text) > MAX_DIGEST_CHARS:
            break
        parts.append((m.doc_id, text))
        total += len(text) + 2
    return "\n\n".join(t for _, t in parts), parts


# ----------------------------------------------------------------------------- changes


@dataclass(frozen=True)
class Change:
    new: str  # doc_id of the announcement / later version
    earlier: tuple[str, ...]  # candidate earlier versions, best first
    changed_at: datetime


def _change_list(store: Store, cfg: dict) -> list[Change]:
    """Every change of the corpus, newest first (cached on the store)."""
    cached = store.__dict__.get("_change_list")
    if cached is not None:
        return cached
    msgs = store.messages
    changes: list[Change] = []
    if cfg.get("graph", {}).get("change_candidates"):
        from orgmemory.graph.temporal import TemporalGraph

        graph = TemporalGraph.from_config(store, cfg)  # the edges the expander and resolver use
        for new, hints in graph.earlier.items():
            ranked = sorted(hints, key=lambda h: h[2])
            earlier = tuple(d for d, _, _ in ranked if msgs[d].date <= msgs[new].date)
            if earlier:
                changes.append(Change(new, earlier, msgs[new].date))
    else:
        groups: dict[str, list[Message]] = {}
        for m in msgs.values():
            groups.setdefault(m.group_id, []).append(m)
        for members in groups.values():
            members.sort(key=lambda m: (m.date, m.doc_id))
            for i in range(1, len(members)):
                earlier = tuple(m.doc_id for m in reversed(members[:i]))  # nearest earlier first
                changes.append(Change(members[i].doc_id, earlier, members[i].date))
    changes.sort(key=lambda c: (c.changed_at, c.new), reverse=True)
    store.__dict__["_change_list"] = changes
    return changes


def cursor(change: Change) -> str:
    return f"{change.changed_at.isoformat()}|{change.new}"


def parse_before(value: str | None) -> tuple[datetime, str] | None:
    """A cursor from `next_before`, or a date / datetime (changes strictly before it)."""
    if not value:
        return None
    stamp, _, doc_id = value.partition("|")
    if len(stamp) == 10:
        when = datetime.combine(date.fromisoformat(stamp), time.min)
    else:
        when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    when = when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)
    return when, doc_id


def visible_changes(
    store: Store, cfg: dict, readable: frozenset[str], limit: int, before: tuple[datetime, str] | None
) -> tuple[list[tuple[Change, str]], str | None]:
    """((change, readable old doc_id), ...) newest first, and the cursor of the next page (or None)."""
    page: list[tuple[Change, str]] = []
    for change in _change_list(store, cfg):
        if before is not None and (change.changed_at, change.new) >= before:
            continue
        if change.new not in readable:
            continue
        old = next((d for d in change.earlier if d in readable), None)
        if old is None:
            continue
        if len(page) == limit:
            return page, cursor(page[-1][0])
        page.append((change, old))
    return page, None
