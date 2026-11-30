"""The gold-answer rule that every temporal metric (TA@1, Stale@1, Future@1) relies on."""

from datetime import datetime, timezone

import pytest

from orgmemory.schemas import EvalItem, TimeWindow, Version


def utc(y, m, d):
    return datetime(y, m, d, tzinfo=timezone.utc)


MARCH = Version("v_march", utc(2000, 3, 6))  # board approves $2M
JUNE = Version("v_june", utc(2000, 6, 15))  # reduced to $1.5M
SPRING_2000 = TimeWindow(utc(2000, 3, 1), utc(2000, 5, 31))


def item(intent, window=SPRING_2000, versions=(JUNE, MARCH)):  # versions deliberately out of order
    return EvalItem("T1", "test", "changed", "q", window, intent, versions, support_ids=("s1",))


def test_as_of_picks_version_in_force_at_window_end():
    it = item("as_of")
    assert it.gold() == "v_march"
    assert it.stale_ids() == frozenset()
    assert it.future_ids() == {"v_june"}


def test_current_picks_latest_and_marks_older_as_stale():
    it = item("current")
    assert it.gold() == "v_june"
    assert it.stale_ids() == {"v_march"}
    assert it.future_ids() == frozenset()


def test_as_of_before_first_version_has_no_gold():
    it = item("as_of", window=TimeWindow(utc(2000, 1, 1), utc(2000, 1, 31)))
    assert it.gold() is None and it.stale_ids() == frozenset()


def test_relevant_ids_include_all_versions_and_support():
    assert item("as_of").relevant_ids() == {"v_march", "v_june", "s1"}


def test_window_must_be_ordered():
    with pytest.raises(ValueError):
        TimeWindow(utc(2000, 2, 1), utc(2000, 1, 1))
