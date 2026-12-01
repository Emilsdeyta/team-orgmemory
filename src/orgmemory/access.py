"""Who may read what (docs/ARCHITECTURE.md §4.1).

The readable set is computed once per principal, before retrieval. Every later stage (search, graph
expansion, reranking, the timeline and the LLM prompt) only ever sees messages from that set.

Rules, default deny:
  executive  every message
  head       messages of the departments they are responsible for, plus the employee rules
  employee   messages they took part in (sender or recipient),
             department-visible items of their own departments, and company-visible items
A message with no participants, no department and private visibility is readable only by executives.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from orgmemory.schemas import Message, Principal


class AccessViolation(RuntimeError):
    """A stage produced a message the principal may not read. Always a bug, never a user error."""


def can_read(principal: Principal, message: Message) -> bool:
    if principal.role == "executive":
        return True
    if principal.user_id in message.participants:
        return True
    if message.visibility == "company":
        return True
    shared = principal.departments & message.departments
    if not shared:
        return False
    return principal.role == "head" or message.visibility == "department"


class AccessIndex:
    """Precomputed lookups so that a principal's readable set costs set unions, not a corpus scan."""

    def __init__(self, messages: Iterable[Message]) -> None:
        self._all: set[str] = set()
        self._by_participant: dict[str, set[str]] = defaultdict(set)
        self._by_department: dict[str, set[str]] = defaultdict(set)
        self._dept_visible: dict[str, set[str]] = defaultdict(set)
        self._company: set[str] = set()
        for m in messages:
            self._all.add(m.doc_id)
            for p in m.participants:
                self._by_participant[p].add(m.doc_id)
            for d in m.departments:
                self._by_department[d].add(m.doc_id)
                if m.visibility == "department":
                    self._dept_visible[d].add(m.doc_id)
            if m.visibility == "company":
                self._company.add(m.doc_id)
        self._cache: dict[Principal, frozenset[str]] = {}

    def readable(self, principal: Principal) -> frozenset[str]:
        if principal not in self._cache:
            self._cache[principal] = frozenset(self._compute(principal))
        return self._cache[principal]

    def _compute(self, p: Principal) -> set[str]:
        if p.role == "executive":
            return set(self._all)
        ids = set(self._by_participant.get(p.user_id, ())) | self._company
        for d in p.departments:
            ids |= self._by_department[d] if p.role == "head" else self._dept_visible[d]
        return ids


def check(stage: str, doc_ids: Iterable[str], readable: frozenset[str]) -> None:
    """Raise if a stage let through anything outside the readable set."""
    leaked = [d for d in doc_ids if d not in readable]
    if leaked:
        raise AccessViolation(f"{stage} returned {len(leaked)} unreadable message(s), e.g. {leaked[0]}")
