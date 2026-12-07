"""Tests for configs/org.yaml personas, visibility rules, thread/graph helpers, and build_messages (#32)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from orgmemory.access import (
    AccessIndex,
    access_scope,
    can_read,
    find_trap_candidates,
    load_org_policy,
    load_personas,
)
from orgmemory.ingest.build_messages import build_messages
from orgmemory.schemas import Message, Principal
from orgmemory.store import Store, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
ORG_YAML = ROOT / "configs" / "org.yaml"
SELECTED_USERS = ROOT / "results" / "enron_stats" / "selected_users.txt"
OWNER_ADDRESSES = ROOT / "results" / "enron_stats" / "owner_addresses.json"


def utc(y: int, m: int, d: int, h: int = 10) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def test_org_yaml_covers_all_mailboxes_and_valid_personas():
    policy = load_org_policy(ORG_YAML)
    selected = {
        line.strip()
        for line in SELECTED_USERS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert set(policy.departments) == selected

    assert policy.default_visibility == "private"
    assert policy.message_visibility("email") == "private"
    assert policy.message_visibility("meeting") == "department"
    assert policy.message_visibility("document") == "private"
    assert policy.message_visibility("unknown_source") == "private"

    owners = json.loads(OWNER_ADDRESSES.read_text(encoding="utf-8"))
    roles = {p.role for p in policy.personas.values()}
    assert roles == {"executive", "head", "employee"}

    all_depts = set(policy.departments.values())
    covered_depts = {d for p in policy.personas.values() for d in p.departments}
    assert covered_depts == all_depts

    for pid, spec in policy.personas.items():
        assert spec.mailbox in policy.departments
        assert spec.user_id == owners[spec.mailbox]["address"]
        assert policy.departments[spec.mailbox] in spec.departments
        assert spec.alias
        # Alias must never expose the real Enron person's surname
        surname = spec.mailbox.split("-")[0]
        assert surname not in spec.alias.lower(), f"{pid}: alias leaks real surname {surname!r}"


def test_persona_visibility_and_mailbox_scope():
    policy = load_org_policy(ORG_YAML)
    personas = load_personas(ORG_YAML)
    assert set(personas) == set(policy.personas)

    assert access_scope(policy.principal("ceo")) == "all"
    assert access_scope(policy.principal("legal")) == "accessible"
    assert access_scope(policy.principal("trader")) == "accessible"

    assert len(policy.mailbox_scope("ceo")) == 30
    legal_mbs = policy.mailbox_scope("legal")
    assert "haedicke-m" in legal_mbs and "bass-e" not in legal_mbs
    assert policy.mailbox_scope("trader") == frozenset({"bass-e"})

    banner = personas["trader"].banner_info()
    assert banner["scope"] == "accessible"
    assert banner["restricted"] is True
    assert banner["departments"] == ["trading"]
    assert "user_id" not in banner


def test_thread_graph_and_trap_helpers():
    policy = load_org_policy(ORG_YAML)
    ceo = policy.principal("ceo")
    legal_head = policy.principal("legal")
    legal_emp = policy.principal("legal_counsel")
    trader = policy.principal("trader")

    # Thread t1: m1 (legal + trader participated), m2 (private legal-only follow-up), m3 (legal meeting)
    m1 = Message(
        doc_id="m1",
        tenant="enron",
        source="email",
        date=utc(2001, 3, 1, 9),
        sender=legal_head.user_id,
        recipients=(trader.user_id,),
        subject="Gas contract",
        body="Initial terms shared with trading.",
        thread_id="t1",
        group_id="g1",
        split="test",
        participants=frozenset({legal_head.user_id, trader.user_id}),
        departments=frozenset({"legal", "trading"}),
        visibility="private",
    )
    m2 = Message(
        doc_id="m2",
        tenant="enron",
        source="email",
        date=utc(2001, 3, 2, 11),
        sender=legal_head.user_id,
        recipients=(legal_emp.user_id,),
        subject="RE: Gas contract",
        body="Internal legal privilege notes.",
        thread_id="t1",
        group_id="g1",
        split="test",
        participants=frozenset({legal_head.user_id, legal_emp.user_id}),
        departments=frozenset({"legal"}),
        visibility="private",
    )
    m3 = Message(
        doc_id="m3",
        tenant="enron",
        source="meeting",
        date=utc(2001, 3, 3, 14),
        sender=legal_head.user_id,
        recipients=(),
        subject="Legal weekly",
        body="Legal department meeting minutes.",
        thread_id="t2",
        group_id="g2",
        split="test",
        participants=frozenset({legal_head.user_id}),
        departments=frozenset({"legal"}),
        visibility="department",
    )
    # Employee in legal who did NOT participate in m1 (no trader, no tana.jones)
    m4 = Message(
        doc_id="m4",
        tenant="enron",
        source="email",
        date=utc(2001, 3, 4, 10),
        sender="kay.mann@enron.com",
        recipients=(legal_head.user_id,),
        subject="Confidential settlement",
        body="Settlement amount is $10M.",
        thread_id="t3",
        group_id="g3",
        split="test",
        participants=frozenset({"kay.mann@enron.com", legal_head.user_id}),
        departments=frozenset({"legal"}),
        visibility="private",
    )

    msgs = [m1, m2, m3, m4]
    idx = AccessIndex(msgs)

    # CEO reads everything
    assert idx.readable(ceo) == frozenset({"m1", "m2", "m3", "m4"})
    # Legal head reads all legal messages (even m4 where legal_emp wasn't a participant)
    assert idx.readable(legal_head) == frozenset({"m1", "m2", "m3", "m4"})
    # Legal employee reads participated m2 + department-visible meeting m3, NOT m1 or m4
    assert idx.readable(legal_emp) == frozenset({"m2", "m3"})
    assert not can_read(legal_emp, m4)
    # Trader reads only participated m1, even though m2 is in the same thread t1
    assert idx.readable(trader) == frozenset({"m1"})
    assert idx.readable_threads(trader) == frozenset({"t1"})
    assert idx.readable_in_thread(trader, "t1") == ["m1"]
    assert idx.readable_in_thread(legal_head, "t1") == ["m1", "m2"]
    assert idx.filter_readable(trader, ["m2", "m1", "m4"]) == ["m1"]
    # Graph edge m2 -> m1 is readable by legal_head, NOT by trader
    assert idx.is_readable_edge(legal_head, "m2", "m1")
    assert not idx.is_readable_edge(trader, "m2", "m1")

    # Trap candidates for trader vs ceo
    traps = find_trap_candidates(trader, ceo, msgs, index=idx)
    assert [m.doc_id for m in traps] == ["m2", "m3", "m4"]


def test_build_messages_and_store_roundtrip(tmp_path: Path):
    policy = load_org_policy(ORG_YAML)
    clean_df = pd.DataFrame(
        [
            {
                "doc_id": "doc_legal_1",
                "date": utc(2001, 4, 10, 12),
                "sender": "mark.haedicke@enron.com",
                "to": ["tana.jones@enron.com"],
                "cc": [],
                "subject": "ISDA policy",
                "body": "Updated ISDA review guidelines.",
                "mailboxes": ["haedicke-m", "jones-t"],
            },
            {
                "doc_id": "doc_unmapped",
                "date": utc(2001, 4, 11, 15),
                "sender": "external@partner.com",
                "to": [],
                "cc": [],
                "subject": "Orphan note",
                "body": "No mailbox department mapped.",
                "mailboxes": ["unknown-box"],
            },
        ]
    )
    threads_df = pd.DataFrame(
        [
            {"doc_id": "doc_legal_1", "thread_id": "th_1", "group_id": "gr_1"},
            {"doc_id": "doc_unmapped", "thread_id": "th_2", "group_id": "gr_2"},
        ]
    )
    splits = {"gr_1": "test", "gr_2": "val"}

    msgs = list(build_messages(clean_df, threads_df, splits, policy))
    out_path = tmp_path / "messages.jsonl"
    write_jsonl(msgs, out_path)

    store = Store.from_jsonl(out_path)
    assert len(store) == 2

    m_legal = store.messages["doc_legal_1"]
    assert m_legal.split == "test"
    assert m_legal.visibility == "private"
    assert m_legal.departments == frozenset({"legal"})
    assert m_legal.participants == frozenset({"mark.haedicke@enron.com", "tana.jones@enron.com"})

    # Missing department -> default deny (only executive reads doc_unmapped)
    m_orphan = store.messages["doc_unmapped"]
    assert m_orphan.departments == frozenset()
    assert m_orphan.visibility == "private"
    assert can_read(policy.principal("ceo"), m_orphan)
    assert not can_read(policy.principal("legal"), m_orphan)
    assert not can_read(Principal("anyone@enron.com", "employee", frozenset({"legal"})), m_orphan)


def test_build_messages_rejects_missing_thread_or_split():
    policy = load_org_policy(ORG_YAML)
    clean_df = pd.DataFrame(
        [
            {
                "doc_id": "d1",
                "date": utc(2001, 1, 1),
                "sender": "a@enron.com",
                "to": [],
                "cc": [],
                "subject": "S",
                "body": "B",
                "mailboxes": ["bass-e"],
            }
        ]
    )
    with pytest.raises(KeyError):
        list(build_messages(clean_df, pd.DataFrame(columns=["doc_id", "thread_id", "group_id"]), {}, policy))

    threads_df = pd.DataFrame([{"doc_id": "d1", "thread_id": "t1", "group_id": "g1"}])
    with pytest.raises(KeyError):
        list(build_messages(clean_df, threads_df, {}, policy))
