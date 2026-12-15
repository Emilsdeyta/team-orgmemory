from datetime import datetime, timezone

import pytest

from orgmemory import registry
from orgmemory.query.calendar import CalendarPlanner

NOW = datetime(2002, 6, 25, 20, 24, 8, tzinfo=timezone.utc)


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def planner():
    return CalendarPlanner(NOW)


@pytest.mark.parametrize(
    "question",
    [
        "What final termination payment did Merced agree to?",
        "Which March 1999 agreements did Sally Beck sign on behalf of ECT?",
        "In the 2/15 Amerex checkout follow-up, what was resolved for deal 524267?",
        "For the Virginia Natural Gas November 2001 production, what is Priscilla asking?",
        "What did Sara say about Merced's proposal to pay over time?",
        "What prepayment amount to Reliant is planned for Thursday, February 21?",
    ],
)
def test_a_date_that_names_the_thing_keeps_the_question_about_now(planner, question):
    plan = planner.plan(question)
    assert plan.intent == "current"
    assert (plan.window.start, plan.window.end) == (NOW, NOW)
    assert not plan.explicit_date


@pytest.mark.parametrize(
    ("question", "start", "end"),
    [
        ("As of 12 March 2002, when was the meeting?", utc(2002, 3, 12), utc(2002, 3, 12, 23, 59, 59)),
        ("As of May 12, 2001, on which day was the call?", utc(2001, 5, 12), utc(2001, 5, 12, 23, 59, 59)),
        ("As of June 1999, what travel dates were set?", utc(1999, 6, 1), utc(1999, 6, 30, 23, 59, 59)),
        ("What severance package did Enron offer in 2001?", utc(2001, 1, 1), utc(2001, 12, 31, 23, 59, 59)),
        ("In March 2001, what was the budget?", utc(2001, 3, 1), utc(2001, 3, 31, 23, 59, 59)),
        ("Back on 26 August 2001, which session was booked?", utc(2001, 8, 26), utc(2001, 8, 26, 23, 59, 59)),
        ("What was the rate as of Q3 2001?", utc(2001, 7, 1), utc(2001, 9, 30, 23, 59, 59)),
        ("What was planned as of summer 2000?", utc(2000, 6, 1), utc(2000, 8, 31, 23, 59, 59)),
        ("What was the limit as of last year?", utc(2001, 1, 1), utc(2001, 12, 31, 23, 59, 59)),
        ("What was the limit before 1 May 2001?", utc(2001, 4, 30, 23, 59, 59), utc(2001, 4, 30, 23, 59, 59)),
    ],
)
def test_a_date_in_a_time_slot_sets_an_as_of_window(planner, question, start, end):
    plan = planner.plan(question)
    assert plan.intent == "as_of" and plan.explicit_date
    assert (plan.window.start, plan.window.end) == (start, end)


def test_early_and_late_narrow_a_month(planner):
    early = planner.plan("As of early January 2001, what salary was proposed?").window
    late = planner.plan("As of late January 2001, what salary was proposed?").window
    assert early.start == utc(2001, 1, 1) and early.end < utc(2001, 1, 12)
    assert late.start > utc(2001, 1, 20) and late.end == utc(2001, 1, 31, 23, 59, 59)


def test_a_date_after_the_corpus_clock_is_ignored(planner):
    assert planner.plan("As of March 2005, what is the budget?").intent == "current"


def test_how_did_it_change_is_history(planner):
    plan = planner.plan("How did the West pipeline budget change over time?")
    assert plan.intent == "history"
    assert (plan.window.start, plan.window.end) == (NOW, NOW)


def test_registered_as_calendar_and_reads_the_corpus_clock():
    registry.load_components()
    p = registry.create("planner", "calendar", None, {"corpus": {"now": "2002-06-25T20:24:08+00:00"}})
    assert p.plan("What is the budget?").now == NOW
