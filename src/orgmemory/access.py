"""Who may read what (docs/ARCHITECTURE.md §4.1, issue #32).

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

from orgmemory.schemas import Message, Principal, Role, Visibility

_VISIBILITY = frozenset(get_args(Visibility))
_ROLES = frozenset(get_args(Role))


class AccessViolation(RuntimeError):
    """A stage produced a message the principal may not read. Always a bug, never a user error."""


def access_scope(principal: Principal) -> Literal["all", "accessible"]:
    """Return 'all' for executives and 'accessible' for scoped roles (used by API/UI banners)."""
    return "all" if principal.role == "executive" else "accessible"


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


@dataclass(frozen=True)
class PersonaSpec:
    """Configured demo/UI persona backed by a real corpus address and a public display alias."""

    persona_id: str
    user_id: str
    role: Role
    departments: frozenset[str] = frozenset()
    alias: str = ""
    mailbox: str | None = None
    description: str = ""

    def to_principal(self) -> Principal:
        return Principal(user_id=self.user_id, role=self.role, departments=self.departments)

    @property
    def scope(self) -> Literal["all", "accessible"]:
        return access_scope(self.to_principal())

    def banner_info(self) -> dict[str, Any]:
        """Safe UI/API metadata for #35 persona switcher and 'accessible sources' banner."""
        return {
            "id": self.persona_id,
            "alias": self.alias or self.persona_id,
            "role": self.role,
            "departments": sorted(self.departments),
            "scope": self.scope,
            "restricted": self.scope == "accessible",
        }


@dataclass(frozen=True)
class OrgPolicy:
    """Organisation access metadata policy loaded from ``configs/org.yaml``."""

    departments: dict[str, str] = field(default_factory=dict)
    default_visibility: Visibility = "private"
    visibility_by_source: dict[str, Visibility] = field(default_factory=dict)
    personas: dict[str, PersonaSpec] = field(default_factory=dict)

    def message_departments(self, mailboxes: Iterable[str]) -> frozenset[str]:
        """Map holding mailbox names to configured department names (unknown -> omitted)."""
        return frozenset(self.departments[mb] for mb in mailboxes if mb in self.departments)

    def message_visibility(self, source: str, explicit: str | None = None) -> Visibility:
        """Resolve visibility with default-deny fallback to ``self.default_visibility``."""
        if explicit is not None:
            if explicit not in _VISIBILITY:
                raise ValueError(f"unknown visibility {explicit!r}")
            return explicit  # type: ignore[return-value]
        return self.visibility_by_source.get(source, self.default_visibility)

    @staticmethod
    def message_participants(sender: str, recipients: Iterable[str]) -> frozenset[str]:
        """Normalised participant address set (sender + recipients)."""
        addrs = [sender, *recipients]
        return frozenset(a.strip().lower() for a in addrs if isinstance(a, str) and a.strip())

    def principal(self, persona_id: str) -> Principal:
        if persona_id not in self.personas:
            raise KeyError(f"unknown persona {persona_id!r}")
        return self.personas[persona_id].to_principal()

    def mailbox_scope(self, persona_id: str) -> frozenset[str]:
        """Mailboxes whose department is accessible to ``persona_id`` at department level."""
        spec = self.personas.get(persona_id)
        if spec is None:
            raise KeyError(f"unknown persona {persona_id!r}")
        if spec.role == "executive":
            return frozenset(self.departments)
        if spec.role == "head":
            return frozenset(mb for mb, dept in self.departments.items() if dept in spec.departments)
        # Employees only read participated emails; mailbox ownership gives at most own mailbox.
        return frozenset({spec.mailbox}) if spec.mailbox and spec.mailbox in self.departments else frozenset()


def _parse_visibility(value: Any, context: str) -> Visibility:
    if value not in _VISIBILITY:
        raise ValueError(f"{context}: unknown visibility {value!r}")
    return value  # type: ignore[return-value]


def load_org_policy(path: str | Path = "configs/org.yaml") -> OrgPolicy:
    """Load mailbox departments, default-deny visibility rules, and demo personas from YAML."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    depts = {str(k): str(v) for k, v in (data.get("departments") or {}).items()}

    vis_raw = data.get("visibility") or {}
    default_vis = _parse_visibility(vis_raw.get("default", "private"), "visibility.default")
    by_source = {
        str(src): _parse_visibility(val, f"visibility.by_source.{src}")
        for src, val in (vis_raw.get("by_source") or {}).items()
    }

    personas: dict[str, PersonaSpec] = {}
    for pid, raw in (data.get("personas") or {}).items():
        role = raw.get("role")
        if role not in _ROLES:
            raise ValueError(f"persona {pid!r}: unknown role {role!r}")
        user_id = raw.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(f"persona {pid!r}: missing user_id")
        personas[str(pid)] = PersonaSpec(
            persona_id=str(pid),
            user_id=user_id.strip().lower(),
            role=role,
            departments=frozenset(str(d) for d in raw.get("departments", ())),
            alias=str(raw.get("alias", "")).strip(),
            mailbox=str(raw["mailbox"]).strip() if raw.get("mailbox") else None,
            description=str(raw.get("description", "")).strip(),
        )

    return OrgPolicy(
        departments=depts,
        default_visibility=default_vis,
        visibility_by_source=by_source,
        personas=personas,
    )


def load_personas(path: str | Path = "configs/org.yaml") -> dict[str, PersonaSpec]:
    """Convenience loader returning configured persona specs keyed by persona ID."""
    return load_org_policy(path).personas


class AccessIndex:
    """Precomputed lookups so that a principal's readable set costs set unions, not a corpus scan."""

    def __init__(self, messages: Iterable[Message]) -> None:
        self._messages: dict[str, Message] = {}
        self._all: set[str] = set()
        self._by_participant: dict[str, set[str]] = defaultdict(set)
        self._by_department: dict[str, set[str]] = defaultdict(set)
        self._dept_visible: dict[str, set[str]] = defaultdict(set)
        self._by_thread: dict[str, list[Message]] = defaultdict(list)
        self._by_group: dict[str, set[str]] = defaultdict(set)
        self._company: set[str] = set()
        for m in messages:
            self._messages[m.doc_id] = m
            self._all.add(m.doc_id)
            self._by_thread[m.thread_id].append(m)
            self._by_group[m.group_id].add(m.doc_id)
            for p in m.participants:
                self._by_participant[p].add(m.doc_id)
            for d in m.departments:
                self._by_department[d].add(m.doc_id)
                if m.visibility == "department":
                    self._dept_visible[d].add(m.doc_id)
            if m.visibility == "company":
                self._company.add(m.doc_id)
        for thread_msgs in self._by_thread.values():
            thread_msgs.sort(key=lambda m: (m.date, m.doc_id))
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

    def readable_threads(self, principal: Principal) -> frozenset[str]:
        """Thread IDs containing at least one message ``principal`` may read."""
        allowed = self.readable(principal)
        return frozenset(self._messages[d].thread_id for d in allowed)

    def readable_groups(self, principal: Principal) -> frozenset[str]:
        """Group IDs containing at least one message ``principal`` may read."""
        allowed = self.readable(principal)
        return frozenset(self._messages[d].group_id for d in allowed)

    def readable_in_thread(self, principal: Principal, thread_id: str) -> list[str]:
        """Chronologically ordered ``doc_id``s inside ``thread_id`` that ``principal`` may read."""
        allowed = self.readable(principal)
        return [m.doc_id for m in self._by_thread.get(thread_id, ()) if m.doc_id in allowed]

    def filter_readable(self, principal: Principal, doc_ids: Iterable[str]) -> list[str]:
        """Keep only ``doc_ids`` inside ``principal``'s readable set, preserving order."""
        allowed = self.readable(principal)
        return [d for d in doc_ids if d in allowed]

    def is_readable_edge(self, principal: Principal, src_doc_id: str, dst_doc_id: str) -> bool:
        """True iff both endpoints of a graph edge (reply_to, supersedes) are readable (#34)."""
        allowed = self.readable(principal)
        return src_doc_id in allowed and dst_doc_id in allowed


def find_trap_candidates(
    asker: Principal,
    authorized: Principal,
    messages: Iterable[Message],
    index: AccessIndex | None = None,
) -> list[Message]:
    """Messages readable by ``authorized`` (e.g. executive) and unreadable by ``asker`` (#10 traps)."""
    msg_list = list(messages)
    idx = index if index is not None else AccessIndex(msg_list)
    asker_ok = idx.readable(asker)
    auth_ok = idx.readable(authorized)
    return [m for m in msg_list if m.doc_id in auth_ok and m.doc_id not in asker_ok]


def check(stage: str, doc_ids: Iterable[str], readable: frozenset[str]) -> None:
    """Raise if a stage let through anything outside the readable set."""
    leaked = [d for d in doc_ids if d not in readable]
    if leaked:
        raise AccessViolation(f"{stage} returned {len(leaked)} unreadable message(s), e.g. {leaked[0]}")
