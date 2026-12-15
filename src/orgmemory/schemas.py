"""Data contracts shared by every module (docs/ARCHITECTURE.md, section 2).

Change a contract only in a pull request reviewed by all module owners: ingest, graph, retrieval,
summary, API and evaluation code all read and write these records.

Conventions
  * ``doc_id`` is a content hash (``ingest.enron.EnronMessage.doc_id``), never a file path.
  * Every datetime is timezone-aware UTC.
  * "now" is the corpus clock from the config, never the machine clock: for Enron, "last year"
    is relative to the end of the corpus, not to 2026.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

Source = Literal["email", "meeting", "document"]
Split = Literal["train", "val", "test"]
Intent = Literal["as_of", "current", "history"]
QuestionType = Literal["standard", "changed", "unanswerable"]
Visibility = Literal["private", "department", "company"]
Role = Literal["executive", "head", "employee"]


@dataclass(frozen=True)
class Message:
    """One deduplicated, cleaned source item: an e-mail, a meeting segment or a document section."""

    doc_id: str
    tenant: str  # "enron", "meetingbank/<city>": one organisation per index, corpora are never mixed
    source: Source
    date: datetime
    sender: str
    recipients: tuple[str, ...]
    subject: str
    body: str  # quoted replies, signatures and disclaimers removed
    thread_id: str  # reconstructed reply chain
    group_id: str  # threads sharing a non-generic subject; joined by near copies into the split unit
    split: Split
    participants: frozenset[str]  # sender and recipients (e-mail addresses)
    departments: frozenset[str]  # departments the item belongs to (from the mailboxes that hold it)
    visibility: Visibility = "private"  # e-mail is private; meeting notes and documents may be wider


@dataclass(frozen=True)
class Principal:
    """Who is asking. The rule that decides what they may read lives in orgmemory.access."""

    user_id: str  # e-mail address
    role: Role
    departments: frozenset[str] = frozenset()  # member of (employee) or responsible for (head)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # f"{doc_id}:{i}"
    doc_id: str
    text: str  # "YYYY-MM-DD | sender | subject\n" + a window of at most 256 tokens


@dataclass(frozen=True)
class TimeWindow:
    """Reference time of a question, closed interval. A question without a date gets [now, now]."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError(f"window start {self.start} is after its end {self.end}")


@dataclass(frozen=True)
class QueryPlan:
    text: str
    now: datetime  # corpus clock
    window: TimeWindow
    intent: Intent
    explicit_date: bool  # False: the question had no date and the window defaulted to [now, now]


@dataclass
class Candidate:
    doc_id: str
    chunk_id: str
    date: datetime
    group_id: str
    via: str = "retrieval"  # "retrieval" | "graph:thread" | "graph:supersedes"
    scores: dict[str, float] = field(default_factory=dict)  # each stage adds its own: bm25, dense, rrf, m2

    @property
    def score(self) -> float:
        """Score of the last stage that scored this candidate."""
        return next(reversed(self.scores.values())) if self.scores else 0.0


@dataclass
class Resolution:
    """Output of the temporal resolver: a rule over M2 scores, dates and supersedes edges."""

    as_of: Candidate | None  # latest relevant version dated on or before window.end
    current: Candidate | None  # latest relevant version overall
    changed: bool  # current supersedes as_of
    timeline: list[Candidate] = field(default_factory=list)  # the version chain, oldest first


@dataclass
class Answer:
    found: bool  # False: the UI says "not found in the sources"; also when nothing readable matches
    sentences: list[tuple[str, tuple[str, ...]]]  # (sentence, cited doc_ids)
    resolution: Resolution | None
    scope: Literal["all", "accessible"] = "all"  # "accessible": built only from what the asker may read
    timings_ms: dict[str, float] = field(default_factory=dict)
    plan: QueryPlan | None = None  # how the question was read: window, intent (shown in the UI)


# ----------------------------------------------------------------------------- dev / test items


@dataclass(frozen=True)
class Version:
    doc_id: str
    date: datetime


@dataclass(frozen=True)
class EvalItem:
    """One evaluation question, verified by an annotator.

    Annotators record every version of the decision and the question's time window; the gold
    answer is derived from them, so all metrics share one definition of "the valid version".
    """

    qid: str
    split: Literal["val", "test"]
    qtype: QuestionType
    question: str
    window: TimeWindow
    intent: Intent
    versions: tuple[Version, ...]  # every version of the decision, any order; empty if unanswerable
    support_ids: tuple[str, ...] = ()  # other messages that help answer; count as relevant for Recall@k

    def _ordered(self) -> list[Version]:
        return sorted(self.versions, key=lambda v: v.date)

    def gold(self) -> str | None:
        """The doc_id that should come first: in force at window.end (as_of) or the latest one.

        None for an as-of question asked before the first version: nothing was decided yet.
        """
        ordered = self._ordered()
        if self.intent == "as_of":
            ordered = [v for v in ordered if v.date <= self.window.end]
        return ordered[-1].doc_id if ordered else None

    def stale_ids(self) -> frozenset[str]:
        """Older versions than the gold one: ranking one first is the "outdated decision" error."""
        gold = self.gold()
        ids = [v.doc_id for v in self._ordered()]
        return frozenset(ids[: ids.index(gold)]) if gold is not None else frozenset()

    def future_ids(self) -> frozenset[str]:
        """Versions dated after window.end: wrong for an as-of question (not decided yet)."""
        if self.intent != "as_of":
            return frozenset()
        return frozenset(v.doc_id for v in self.versions if v.date > self.window.end)

    def relevant_ids(self) -> frozenset[str]:
        """Recall@k and MRR count any version or supporting message as a hit."""
        return frozenset(v.doc_id for v in self.versions) | frozenset(self.support_ids)
