from datetime import UTC, datetime, timedelta

import pandas as pd

from orgmemory.ingest.threads import build

T0 = datetime(2001, 3, 1, 9, tzinfo=UTC)
LONG = "The board approved the Longview turbine budget of $25MM through October, see the DASH."


def _table(*rows):
    cols = ["doc_id", "date", "sender", "to", "cc", "subject", "body", "removed"]
    return pd.DataFrame(
        [dict(zip(cols, (f"d{i}", T0 + timedelta(hours=h), s, to, [], subj, body, rem), strict=True))
         for i, (h, s, to, subj, body, rem) in enumerate(rows)]
    )  # fmt: skip


def _outlook(author, subject, text):
    return f"-----Original Message-----\nFrom: {author}\nSent: Thursday\nTo: x\nSubject: {subject}\n\n{text}"


def _parent(out, doc):
    return out.set_index("doc_id").parent_id[doc]


def test_quote_links_the_message_whose_text_opens_the_quote():
    out, counts = build(_table(
        (0, "kay.mann@enron.com", ["a@enron.com"], "Longview", LONG, ""),
        (1, "a@enron.com", ["kay.mann@enron.com"], "RE: Longview", "Agreed.",
         _outlook("Mann, Kay", "Longview", LONG)),
        # a short parent counts only when the quote header names its author
        (2, "kay.mann@enron.com", ["a@enron.com"], "RE: Longview", "Thanks, will do.", ""),
        (3, "a@enron.com", ["kay.mann@enron.com"], "x", "ok",
         _outlook("Mann, Kay", "Longview", "Thanks, will do")),
        (4, "a@enron.com", ["kay.mann@enron.com"], "y", "ok", _outlook("Jones, T", "y", "Thanks, will do")),
        # quotes without a Subject line of their own: an attribution, a Notes header on one line
        (5, "a@enron.com", ["kay.mann@enron.com"], "z", "ok", '"Mann, Kay" wrote:\n> Thanks, will do'),
        (6, "b@enron.com", ["kay.mann@enron.com"], "RE: Longview", "Noted.",
         f"\tKay Mann 03/01/2001 09:00 AM \t To: a@enron.com  cc:   Subject: Longview\n\n{LONG}"),
    ))  # fmt: skip
    assert _parent(out, "d1") == "d0"
    assert _parent(out, "d3") == "d2"
    assert _parent(out, "d4") is None
    assert _parent(out, "d5") == "d2"
    assert _parent(out, "d6") == "d0"


def test_quote_shapes_the_prefix_lookup_used_to_miss():
    mid = "Please send me the revised Longview LLC draft by noon today."  # 49 characters of text
    out, _ = build(_table(
        (0, "kay.mann@enron.com", ["a@enron.com"], "LLC", mid, ""),
        (1, "a@enron.com", ["kay.mann@enron.com"], "RE: LLC", "Sent.", _outlook("Mann, Kay", "LLC", mid)),
        (2, "kay.mann@enron.com", ["a@enron.com"], "Budget", LONG + "\n - budget.xls", ""),
        # attachment markers differ between the sender's copy and the quote
        (3, "a@enron.com", ["kay.mann@enron.com"], "RE: Budget", "Fine.",
         _outlook("Mann, Kay", "Budget", LONG[:40] + " << File: budget.xls >> " + LONG[40:])),
        # "you wrote" names the person the reply goes to
        (4, "kay.mann@enron.com", ["a@enron.com"], "Call", "Thanks, will do.", ""),
        (5, "a@enron.com", ["kay.mann@enron.com"], "RE: Call", "ok", "You wrote:\n> Thanks, will do"),
        (6, "a@enron.com", ["b@enron.com"], "RE: Call", "ok", "You wrote:\n> Thanks, will do"),
        # opens like the budget mail but then differs (a template, or lines lost): no link, no subject guess
        (7, "a@enron.com", ["kay.mann@enron.com"], "RE: Budget", "Done.",
         _outlook("Mann, Kay", "Budget", LONG[:80] + " Lines lost in quoting.")),
        # the same daily text under a new subject is another message
        (8, "wendi.lebrocq@enron.com", ["a@enron.com"], "Approvals 11-16",
         "Please see attached. Wendi LeBrocq", ""),
        (9, "a@enron.com", ["wendi.lebrocq@enron.com"], "RE: Approvals 11-26", "No change.",
         _outlook("Lebrocq, Wendi", "Approvals 11-26", "Please see attached. Wendi LeBrocq")),
    ))  # fmt: skip
    assert _parent(out, "d1") == "d0"
    assert _parent(out, "d3") == "d2"
    assert _parent(out, "d5") == "d4"
    assert _parent(out, "d6") is None
    assert _parent(out, "d7") is None
    assert _parent(out, "d9") is None


def test_same_text_from_two_authors_links_only_when_the_header_names_one():
    out, counts = build(_table(
        (0, "kay.mann@enron.com", ["c@enron.com"], "s", LONG, ""),
        (1, "tana.jones@enron.com", ["c@enron.com"], "s", LONG, ""),
        (2, "c@enron.com", ["kay.mann@enron.com"], "RE: s", "ok", _outlook("Mann, Kay", "s", LONG)),
        (3, "c@enron.com", ["kay.mann@enron.com"], "RE: s", "ok", _outlook("someone", "s", LONG)),
    ))  # fmt: skip
    assert _parent(out, "d2") == "d0"
    assert _parent(out, "d3") is None
    assert counts["links"]["quote_ambiguous_skipped"] == 1


def test_subject_rule_needs_a_recipient_a_window_and_another_sender():
    out, _ = build(_table(
        (0, "kay.mann@enron.com", ["a@enron.com"], "Turbine LLC", "Draft attached.", ""),
        (1, "a@enron.com", ["kay.mann@enron.com"], "RE: Turbine LLC", "Looks good.", ""),
        (2, "b@enron.com", ["kay.mann@enron.com"], "RE: Turbine LLC", "Not on the list.", ""),
        (24 * 20, "a@enron.com", ["kay.mann@enron.com"], "RE: Turbine LLC", "Three weeks later.", ""),
        (0.5, "kay.mann@enron.com", ["kay.mann@enron.com"], "RE: Turbine LLC", "Note to self.", ""),
        # a recipient whose reply does not go back to the parent's sender answers someone else
        (1.5, "a@enron.com", ["b@enron.com"], "RE: Turbine LLC", "Sending to b only.", ""),
        # a reply that quotes a mail we do not hold answers that mail, not the latest one we hold
        (2.5, "a@enron.com", ["kay.mann@enron.com"], "RE: Turbine LLC", "See below.",
         _outlook("Swift, S", "Turbine LLC", "GE needs the signed LLC agreement and the notices by Monday.")),
    ))  # fmt: skip
    assert _parent(out, "d1") == "d0"
    assert _parent(out, "d2") is None
    assert _parent(out, "d3") is None
    assert _parent(out, "d4") is None
    assert _parent(out, "d5") is None
    assert _parent(out, "d6") is None


def test_replies_to_one_message_outside_the_corpus_share_a_thread():
    absent = "Please send your comments on the NorthWestern turbine LLC agreement by Friday."
    out, counts = build(_table(
        (0, "a@enron.com", ["x@nw.com"], "RE: LLC", "Fine with me.", _outlook("Swift, S", "LLC", absent)),
        (5, "b@enron.com", ["x@nw.com"], "RE: LLC", "One change.", _outlook("Swift, S", "LLC", absent)),
        (24 * 30, "c@enron.com", ["x@nw.com"], "RE: LLC", "Late reply.", _outlook("Swift, S", "LLC", absent)),
    ))  # fmt: skip
    t = out.set_index("doc_id").thread_id
    assert t["d0"] == t["d1"] != t["d2"]  # the third comes a month later
    assert out.parent_id.isna().all()
    assert counts["links"]["replies_joined_by_absent_parent"] == 2


def test_groups_join_a_subject_only_through_a_shared_participant():
    out, _ = build(_table(
        (0, "kay.mann@enron.com", ["x@nw.com"], "NorthWestern", "First draft.", ""),
        (500, "kay.mann@enron.com", ["y@nw.com"], "NorthWestern", "Months later, same deal.", ""),
        (1, "tana.jones@enron.com", ["p@acme.com"], "NorthWestern", "Another matter.", ""),
        (2, "kay.mann@enron.com", ["a@enron.com"], "lunch", "Noon?", ""),
        (3, "kay.mann@enron.com", ["a@enron.com"], "lunch", "1pm?", ""),
    ))  # fmt: skip
    g = out.set_index("doc_id").group_id
    assert g["d0"] == g["d1"] != g["d2"]
    assert g["d3"] != g["d4"]  # generic subject
