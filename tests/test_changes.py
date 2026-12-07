import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from orgmemory.ingest.changes import compare, neighbours, newsletters, reports, signals, values


@pytest.mark.parametrize(
    ("text", "kind", "expected"),
    [
        ("by Wednesday, October 10, 2001", "date", {(10, 10)}),
        ("on Oct. 12th and Sept 4", "date", {(10, 12), (9, 4)}),
        ("moved to 3/14 from 3/12/01", "date", {(3, 14), (3, 12)}),
        ("we may 5 people; May 2000 numbers; Room 12", "date", set()),  # not dates
        ("$1.5 million, $1,500,000 and $2MM", "amount", {1_500_000.0, 2_000_000.0}),
        ("up 12 percent from 10.5%", "percent", {12.0, 10.5}),
    ],
)
def test_values_are_normalised(text, kind, expected):
    assert values(text)[kind] == expected


def test_a_value_changed_next_to_a_new_cue():
    old = signals("Complete and submit the nomination form by Wednesday, October 10, 2001.")
    new = signals("In response to your requests, the deadline has been extended to Friday, October 12.")
    assert compare(old, new) == (["extended"], ["date"])


def test_no_change_when_the_old_message_already_says_it_or_the_value_is_only_added():
    text = "The meeting has been moved to Friday, March 9."
    assert compare(signals(text), signals(text)) == ([], [])
    # a new cue with a date the old message never had a version of: a cue, but no changed value
    old = signals("Let's meet about the Calpine presentation.")
    new = signals("The meeting has been moved to Friday, March 9.")
    assert compare(old, new) == (["moved"], [])
    # "revised" is a new draft, not a changed decision
    assert compare(signals("Draft attached."), signals("Attached is the revised agreement."))[0] == []


def test_neighbours_are_strictly_earlier_and_inside_the_horizon():
    x = csr_matrix(np.array([[1, 0], [1, 0], [1, 0], [1, 0.1]], dtype=np.float32))
    x = csr_matrix(x.multiply(1 / np.sqrt(x.multiply(x).sum(axis=1))))
    dates = pd.to_datetime(["1999-01-01", "2001-01-01", "2001-01-01", "2001-02-01"]).to_numpy()
    idx, sim = neighbours(x, dates)
    assert set(idx[0]) == {-1}  # nothing earlier
    assert set(idx[1]) == {-1}  # row 0 is two years older; row 2 is the same minute, not earlier
    assert set(idx[3]) - {-1} == {1, 2}
    assert sim[3].max() == pytest.approx(0.995, abs=1e-3)


def test_reports_and_newsletters():
    week = pd.to_datetime([f"2001-01-{d:02d}" for d in (1, 8, 15, 22, 29)] + ["2001-02-05", "2001-02-12"])
    rows = [("a@enron.com", f"Weekly report {d:%m/%d}", [], d) for d in week]
    rows += [("a@enron.com", "Weekly report 02/19", [], pd.Timestamp("2001-02-19"))]  # 8th week: a report
    rows += [("news@letter.com", "Daily power", ["a@enron.com"], pd.Timestamp("2001-02-20"))]
    rows += [("lawyer@firm.com", "Escrow", ["a@enron.com"], pd.Timestamp("2001-02-21"))]
    rows += [("a@enron.com", "Re: Escrow", ["lawyer@firm.com"], pd.Timestamp("2001-02-22"))]
    df = pd.DataFrame(rows, columns=["sender", "subject", "to", "date"]).assign(cc=[[]] * 11)
    assert reports(df).tolist() == [True] * 8 + [False] * 3
    assert newsletters(df).tolist() == [False] * 8 + [True, False, False]
