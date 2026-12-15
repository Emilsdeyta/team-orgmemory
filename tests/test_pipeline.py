"""End to end on the toy organisation: the same question, different askers."""

import pytest

from orgmemory.access import AccessViolation
from orgmemory.schemas import Candidate

LITIGATION = "What is the litigation reserve for the pipeline dispute?"
BUDGET = "What is the West pipeline budget?"


def cited(answer):
    return {d for _, ids in answer.sentences for d in ids}


def test_executive_gets_the_confidential_answer(pipe, personas):
    a = pipe.ask(LITIGATION, personas["ceo"])
    assert a.found and cited(a) == {"toy-03"} and a.scope == "all"


def test_employee_cannot_see_another_departments_mail(pipe, personas):
    a = pipe.ask(LITIGATION, personas["trader"])
    assert not a.found and a.sentences == [] and a.resolution is None


def test_refusal_does_not_reveal_that_something_exists(pipe, personas):
    hidden = pipe.ask(LITIGATION, personas["trader"])
    absent = pipe.ask("What is the canteen menu on Mars?", personas["trader"])
    strip = lambda a: (a.found, a.sentences, a.resolution, a.scope)  # noqa: E731
    assert strip(hidden) == strip(absent)


def test_participant_gets_answer_scoped_to_their_sources(pipe, personas):
    a = pipe.ask(BUDGET, personas["analyst"])
    assert a.found and cited(a) <= {"toy-01", "toy-02"} and a.scope == "accessible"


def test_department_visible_meeting_reaches_members_only(pipe, personas):
    q = "When will finance send the revised pipeline estimate?"
    assert cited(pipe.ask(q, personas["analyst"])) == {"toy-06"}
    assert "toy-06" not in cited(pipe.ask(q, personas["trader"]))


def test_audit_records_who_asked_and_what_was_cited(dev_cfg, toy_store, personas):
    from orgmemory.pipeline import build_pipeline

    events = []
    build_pipeline(dev_cfg, store=toy_store, audit=events.append).ask(LITIGATION, personas["ceo"])
    assert events == [
        {
            "endpoint": "ask",
            "user": "ceo@org.test",
            "role": "executive",
            "found": True,
            "cited": ["toy-03"],
            "ms": events[0]["ms"],
        }
    ]


def test_audit_logs_question_only_when_asked(dev_cfg, toy_store, personas):
    from orgmemory.pipeline import build_pipeline

    events = []
    cfg = {**dev_cfg, "access": {**dev_cfg.get("access", {}), "log_questions": True}}
    build_pipeline(cfg, store=toy_store, audit=events.append).ask(LITIGATION, personas["ceo"])
    assert events[0]["question"] == LITIGATION

    events.clear()
    cfg = {**dev_cfg, "access": {**dev_cfg.get("access", {}), "audit": False}}
    build_pipeline(cfg, store=toy_store, audit=events.append).ask(LITIGATION, personas["ceo"])
    assert events == []


def test_resolve_returns_timeline_without_answering(dev_cfg, toy_store, personas):
    from orgmemory.pipeline import build_pipeline

    events = []
    out = build_pipeline(dev_cfg, store=toy_store, audit=events.append).resolve(LITIGATION, personas["ceo"])
    assert out.found and out.sentences == [] and out.plan is not None
    assert out.resolution.current.doc_id == "toy-03"
    assert events[0]["endpoint"] == "timeline" and "question" not in events[0]


def test_guard_stops_a_leaky_retriever(pipe, personas, toy_store):
    class Leaky:
        def retrieve(self, plan, readable, k):  # ignores `readable`
            m = toy_store.messages["toy-03"]
            return [Candidate("toy-03", "toy-03:0", m.date, m.group_id, {"x": 1.0})]

    pipe.retriever = Leaky()
    with pytest.raises(AccessViolation):
        pipe.ask(LITIGATION, personas["trader"])


def test_guard_stops_a_leaky_expander(pipe, personas, toy_store):
    class Leaky:
        def expand(self, plan, candidates, readable):
            m = toy_store.messages["toy-03"]
            return candidates + [Candidate("toy-03", "toy-03:0", m.date, m.group_id, {"x": 0.1})]

    pipe.expander = Leaky()
    with pytest.raises(AccessViolation):
        pipe.ask(BUDGET, personas["analyst"])
