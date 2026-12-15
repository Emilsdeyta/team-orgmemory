"""Planner implementations. Owner: Product (role D). Register new ones with @register("planner", name)."""

from __future__ import annotations

from datetime import datetime, timezone

from orgmemory.registry import register
from orgmemory.schemas import QueryPlan, TimeWindow


class FixedClockPlanner:
    """Starting point: every question is about "now" on the corpus clock. Replaced by issue #6."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def plan(self, text: str) -> QueryPlan:
        return QueryPlan(
            text=text,
            now=self.now,
            window=TimeWindow(self.now, self.now),
            intent="current",
            explicit_date=False,
        )


def corpus_now(cfg: dict) -> datetime:
    value = cfg.get("corpus", {}).get("now")
    if value is None:
        raise ValueError("corpus.now is not set: the planner needs the corpus clock, never the machine clock")
    d = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)


@register("planner", "fixed_clock")
def make_fixed_clock(store, cfg):
    return FixedClockPlanner(corpus_now(cfg))


@register("planner", "calendar")
def make_calendar(store, cfg):
    from orgmemory.query.calendar import CalendarPlanner

    return CalendarPlanner(corpus_now(cfg))
