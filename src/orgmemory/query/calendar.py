"""Calendar planner (#6): the question's reference window and intent, on the corpus clock.

A date only sets the window when the question puts it in a time slot: after "as of", "as at",
"back in / on", "at the time of", "before", at the start of the question ("In March 2001, ...", "On
4 June 2001, ...") or as its last words ("... in 2001?"). A date that names the thing asked about
("the March 1999 agreements", "the November 2001 production") leaves the question about now.

Dates are read by ``dateparser`` with the corpus clock as the base, so "last year" means the year
before ``corpus.now``. Seasons, quarters and early/mid/late come from the small tables below.
No window found: [now, now].
"""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta, timezone

from orgmemory.schemas import QueryPlan, TimeWindow

_WH = (
    r"what|when|where|who|whom|whose|which|why|how|did|does|do|is|was|were|had|has|have|are|"
    r"could|would|should|will|can"
)
# the date phrase ends at ", <question word>", at "?" or at the end of the text
_UNTIL = rf"(?=,\s*(?:{_WH})\b|\?|$)"
_STRONG = re.compile(
    rf"\b(?P<cue>as of|as at|back (?:in|on)|at the time of|before)\s+(?P<phrase>.+?){_UNTIL}", re.I
)
_LEADING = re.compile(rf"^\s*(?:in|on|during|by|around)\s+(?P<phrase>[^,?]+?)\s*,\s*(?:{_WH})\b", re.I)
_TRAILING = re.compile(r"\b(?:in|during|around)\s+(?P<phrase>[^,?]+?)\s*\?\s*$", re.I)

_HISTORY = re.compile(
    r"\b(?:timeline|history of|chang(?:e|es|ed) over time|evolution of|"
    r"how (?:has|have|did|had)\b.{0,80}\bchang(?:e|ed)|"
    r"what changes? (?:were|was|have been) made|sequence of)\b",
    re.I,
)

_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS |= {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
_PART = re.compile(r"^(?:the\s+)?(?P<part>early|mid|middle of|late|beginning of|start of|end of)[\s-]+", re.I)
_SEASON = re.compile(
    r"^(?:the\s+)?(?P<season>spring|summer|fall|autumn|winter)(?:\s+of)?\s+(?P<year>\d{4})$", re.I
)
_QUARTER = re.compile(
    r"^(?:the\s+)?(?:q(?P<q1>[1-4])|(?P<q2>first|second|third|fourth) quarter(?: of)?)\s+(?P<year>\d{4})$",
    re.I,
)
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_SEASON_MONTHS = {"spring": (3, 5), "summer": (6, 8), "fall": (9, 11), "autumn": (9, 11)}


def _end_of_day(d: datetime) -> datetime:
    return d.replace(hour=23, minute=59, second=59, microsecond=0)


def _month_window(year: int, m1: int, m2: int) -> tuple[datetime, datetime]:
    last = calendar.monthrange(year, m2)[1]
    start = datetime(year, m1, 1, tzinfo=timezone.utc)
    return start, datetime(year, m2, last, 23, 59, 59, tzinfo=timezone.utc)


def _narrow(start: datetime, end: datetime, part: str) -> tuple[datetime, datetime]:
    """early / mid / late third of a month or a year (a day stays a day)."""
    if (end - start) <= timedelta(days=1):
        return start, end
    part = part.lower()
    third = (end - start) / 3
    if part in ("early", "beginning of", "start of"):
        return start, _end_of_day(start + third)
    if part in ("mid", "middle of"):
        return (start + third).replace(hour=0, minute=0, second=0), _end_of_day(start + 2 * third)
    return (start + 2 * third).replace(hour=0, minute=0, second=0), end


class CalendarPlanner:
    def __init__(self, now: datetime) -> None:
        from dateparser.date import DateDataParser

        self.now = now
        base = now.astimezone(timezone.utc).replace(tzinfo=None)
        self._parser = DateDataParser(
            languages=["en"],
            settings={"RELATIVE_BASE": base, "PREFER_DATES_FROM": "past", "RETURN_AS_TIMEZONE_AWARE": False},
        )

    def window_of(self, phrase: str) -> tuple[datetime, datetime] | None:
        """The closed UTC window a date phrase names, or None if it is not a date."""
        phrase = phrase.strip().rstrip(".")
        if m := _SEASON.match(phrase):
            year, season = int(m["year"]), m["season"].lower()
            if season == "winter":
                start, _ = _month_window(year - 1, 12, 12)
                _, end = _month_window(year, 2, 2)
                return start, end
            return _month_window(year, *_SEASON_MONTHS[season])
        if m := _QUARTER.match(phrase):
            q = int(m["q1"]) if m["q1"] else _ORD[m["q2"].lower()]
            return _month_window(int(m["year"]), 3 * q - 2, 3 * q)
        part = None
        if m := _PART.match(phrase):
            part, phrase = m["part"], phrase[m.end() :]
        data = self._parser.get_date_data(phrase)
        d, period = data.date_obj, data.period
        if d is None:
            return None
        d = d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)
        if period == "year":
            start, end = _month_window(d.year, 1, 12)
        elif period == "month":
            start, end = _month_window(d.year, d.month, d.month)
        elif period == "week":
            monday = (d - timedelta(days=d.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
            start, end = monday, _end_of_day(monday + timedelta(days=6))
        else:
            start = d.replace(hour=0, minute=0, second=0, microsecond=0)
            end = _end_of_day(start)
        if part:
            start, end = _narrow(start, end, part)
        if start > self.now:
            return None
        return start, min(end, self.now)

    def _leading_date(self, phrase: str) -> tuple[datetime, datetime] | None:
        """The longest comma-separated prefix that is a date: "May 12, 2001, on which day" -> May 12, 2001."""
        parts = phrase.split(",")
        for k in range(len(parts), 0, -1):
            if w := self.window_of(",".join(parts[:k])):
                return w
        return None

    def _dated_window(self, text: str) -> tuple[datetime, datetime] | None:
        for m in _STRONG.finditer(text):
            if w := self._leading_date(m["phrase"]):
                if m["cue"].lower() == "before":
                    just_before = w[0] - timedelta(seconds=1)
                    return just_before, just_before
                return w
        for pattern in (_LEADING, _TRAILING):
            if (m := pattern.search(text)) and (w := self.window_of(m["phrase"])):
                return w
        return None

    def plan(self, text: str) -> QueryPlan:
        at_now = TimeWindow(self.now, self.now)
        if _HISTORY.search(text):
            return QueryPlan(text, self.now, at_now, "history", explicit_date=False)
        if w := self._dated_window(text):
            return QueryPlan(text, self.now, TimeWindow(*w), "as_of", explicit_date=True)
        return QueryPlan(text, self.now, at_now, "current", explicit_date=False)
