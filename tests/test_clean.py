"""Cleaning rules (issue #1). Bodies are written in the shapes found in the CMU archive."""

from collections import Counter
from datetime import UTC, datetime, timedelta, timezone

import pytest

from orgmemory.ingest.build_clean import build, merge_same_text, owner_addresses, to_utc
from orgmemory.ingest.clean import (
    clean_body,
    decode_quoted_printable,
    drop_reason,
    is_auto_notification,
    split_quoted,
    strip_signature,
)

OUTLOOK_REPLY = """Reduced to $1.5M, see below.

 -----Original Message-----
From: \tMann, Kay
Sent:\tMonday, March 06, 2000 10:00 AM
To:\tJones, Tana
Subject:\tPipeline budget

The board approved $2M for phase 1."""

NOTES_REPLY = """Agreed, let's move it to Friday.



Kay Mann@ENRON
03/06/2000 10:00 AM
To: Tana Jones/HOU/ECT@ECT
cc:
Subject: Meeting

Can we meet Thursday?"""

NOTES_FORWARD = """FYI

---------------------- Forwarded by Tana Jones/HOU/ECT on 03/06/2000 10:00 AM ---------------------------
The original text."""

DISCLAIMER = """The counterparty signed today.

**********************************************************************
This e-mail is the property of Enron Corp. and/or its relevant affiliate and may contain
confidential and privileged material for the sole use of the intended recipient(s)."""

SIGNATURE = """Please send the final draft by Friday.

Thanks,
Kay

Kay Mann
Enron North America Corp.
1400 Smith Street, EB 3880
Houston, TX 77002
(713) 345-7566"""


def test_outlook_reply_keeps_only_new_text():
    c = clean_body(OUTLOOK_REPLY)
    assert c.own == "Reduced to $1.5M, see below."
    assert "The board approved $2M" in c.removed


def test_notes_reply_header_starts_the_quote():
    c = clean_body(NOTES_REPLY)
    assert c.own == "Agreed, let's move it to Friday."
    assert "Can we meet Thursday?" in c.removed


def test_notes_reply_with_bare_name_line():
    body = (
        "You will be copied.  Thanks for the reminder.\n\nCandace L Bywaters\n05/01/2000 01:21 PM\n"
        "To: Gerald Nemec/HOU/ECT@ECT\ncc:\nSubject: Re: Southern Union\n\nPlease copy me."
    )
    c = clean_body(body)
    assert c.own == "You will be copied.  Thanks for the reminder."
    assert c.removed.startswith("Candace L Bywaters")


def test_sentence_above_a_date_is_not_taken_for_a_name():
    body = "We agreed on this.\n03/06/2000 10:00 AM is when the call starts."
    assert "We agreed on this." in clean_body(body).own


def test_undeclared_quoted_printable_is_decoded():
    body = "content=20\nthat we would like to put into a revised letter agreeem=\nent with ENAP.=20"
    assert decode_quoted_printable(body) == (
        "content \nthat we would like to put into a revised letter agreeement with ENAP. "
    )


def test_single_equals_sign_is_not_decoded():
    assert decode_quoted_printable("set x=20 for the test") == "set x=20 for the test"


def test_notes_forward_block_is_removed():
    assert clean_body(NOTES_FORWARD).own == "FYI"


def test_attribution_over_angle_quotes_keeps_inline_answers():
    own, quoted = split_quoted("Mike Florio wrote:\n> what time?\n\n10:00\n> and where?\nmy office")
    assert own == "\n10:00\nmy office"
    assert quoted.startswith("Mike Florio wrote:")


def test_angle_quoted_lines_are_removed_anywhere():
    own, quoted = split_quoted("> old line\nnew line\n> another old line")
    assert own == "new line"
    assert "old line" in quoted and "another old line" in quoted


def test_enron_disclaimer_is_removed():
    c = clean_body(DISCLAIMER)
    assert c.own == "The counterparty signed today."
    assert "property of Enron" in c.removed


def test_another_firms_footer_is_removed_but_a_privileged_heading_is_kept():
    footer = (
        "This e-mail is sent by a law firm and contains information\nthat may be privileged and "
        "confidential. If you are not the\nintended recipient, please delete the e-mail."
    )
    c = clean_body("Please let me know if you need anything further.\n\nCathy\n\n" + footer)
    assert c.own == "Please let me know if you need anything further.\n\nCathy"
    memo = "PRIVILEGED AND CONFIDENTIAL: ATTORNEY WORK PRODUCT\n\nThe joint survey has yet to be scheduled."
    assert clean_body(memo).own == memo
    notice = "\n\nThis message is to inform you that your eTicket is ready.\nYour itinerary is confidential."
    assert clean_body(notice).own == notice.strip()  # a message that opens like a footer is the message


def test_text_before_a_marker_on_the_same_line_is_kept():
    c = clean_body("Please send to all the VE attys-----Original Message-----\nFrom: T\nSent: x\n\nOld")
    assert c.own == "Please send to all the VE attys"


def test_contact_block_removed_but_sign_off_kept():
    c = clean_body(SIGNATURE)
    assert c.own.startswith("Please send the final draft by Friday.")
    assert c.own.endswith("Kay Mann")  # the name stays, it is part of what the author wrote
    assert "1400 Smith Street" in c.removed and "(713) 345-7566" in c.removed


def test_blackberry_footer_is_removed():
    body = (
        "Thanks I will.\n--------------------------\n"
        "Sent from my BlackBerry Wireless Handheld (www.BlackBerry.net)"
    )
    assert clean_body(body).own == "Thanks I will."


def test_contact_block_ending_with_an_attachment_line():
    body = (
        "Monthly returns attached.\n\nMark Guinney\n345 California Street, Ste. 1400\n"
        "San Francisco, CA  94104\n(415) 733-4487 ph.\n\n - Index returns.xls"
    )
    c = clean_body(body)
    assert c.own == "Monthly returns attached.\n\nMark Guinney"
    assert "Index returns.xls" in c.removed


def test_enron_building_address_lines():
    body = (
        "Do not include them.\n\nCordially,\nMary Cook\n1400 Smith, 38th Floor, Legal\n"
        "Houston, Texas 77002-7361\n(713) 345-7732"
    )
    assert clean_body(body).own.endswith("Mary Cook")


def test_dash_dash_signature_delimiter():
    own, sig = strip_signature("Done.\n-- \nJohn Doe\nVP Trading")
    assert own == "Done." and "VP Trading" in sig


def test_plain_text_is_untouched():
    body = "We will keep the $2M budget.\nNo change for phase 2."
    c = clean_body(body)
    assert c.own == body and c.removed == ""


def test_no_signature_means_nothing_removed():
    assert strip_signature("Short answer: yes.") == ("Short answer: yes.", "")


# Real messages the first version of the signature rule emptied completely (1,311 in the archive).
@pytest.mark.parametrize(
    "body",
    [
        "Do you have a phone number?  thanks",
        "As of this week my e-mail address is timothy.blanchard@enron.com.  Please do not send "
        "anything to tblancha@enron.com.  Thanks.",
        "Could I get a copy of plan B (fax to 713 646-8525)?",
        "let me no how dunn call goes.  415.505.6633.  jeff",
        "407-736-3394",
        "- MidC.xls",
    ],
)
def test_message_made_only_of_contact_like_text_is_kept(body):
    assert clean_body(body).own == body


def test_sentence_with_a_number_is_not_a_signature():
    body = "New pager.\nThe Blackberry also works as a pager.  The number is 877-936-0171."
    assert clean_body(body).own == body


@pytest.mark.parametrize(
    ("sender", "subject"),
    [
        ("no.address@enron.com", "Enron Announcement"),
        ("mailer-daemon@enron.com", "Returned mail"),
        ("kay.mann@enron.com", "Out of Office AutoReply: budget"),
        ("kay.mann@enron.com", "Undeliverable: budget"),
        ("noreply@example.com", "Your order"),
        ("steven.kean@enron.com", "Synchronization Log:"),  # Outlook's own log, filed as sent mail
    ],
)
def test_auto_notifications(sender, subject):
    assert is_auto_notification(sender, subject)


def test_normal_message_is_not_auto():
    assert not is_auto_notification("kay.mann@enron.com", "RE: Out of office plans for the team")


D = datetime(2000, 3, 6, tzinfo=UTC)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"date": None}, "date_outside_1997_2002"),
        ({"date": datetime(1979, 12, 31, tzinfo=UTC)}, "date_outside_1997_2002"),
        ({"date": datetime(2044, 1, 1, tzinfo=UTC)}, "date_outside_1997_2002"),
        ({"n_recipients": 51}, "more_than_50_recipients"),
        ({"sender": "no.address@enron.com"}, "auto_notification"),
        ({"own_text": "  \n "}, "empty_after_cleaning"),
        ({"n_recipients": 50}, None),
        ({}, None),
    ],
)
def test_drop_reason(kwargs, reason):
    base = {"date": D, "sender": "kay.mann@enron.com", "subject": "Budget", "n_recipients": 3,
            "own_text": "ok"}  # fmt: skip
    assert drop_reason(**{**base, **kwargs}) == reason


def test_naive_date_is_read_as_utc():
    assert to_utc(datetime(2000, 3, 6, 10)) == datetime(2000, 3, 6, 10, tzinfo=UTC)
    assert to_utc(datetime(2000, 3, 6, 2, tzinfo=timezone(timedelta(hours=-8)))).hour == 10


RAW = """Message-ID: <{mid}.JavaMail.evans@thyme>
Date: {date}
From: {frm}
To: bob@enron.com
Subject: {subj}

{body}
"""


def _raw(mid, body, frm="alice@enron.com", date="Mon, 6 Mar 2000 10:00:00 -0800 (PST)", subj="Budget"):
    return RAW.format(mid=mid, body=body, frm=frm, date=date, subj=subj)


def test_build_dedups_cleans_and_counts():
    items = [
        ("alice-a/_sent_mail/1.", _raw(1, "Approved $2M.")),
        ("alice-a/all_documents/7.", _raw(1, "Approved $2M.")),  # same message, second folder
        ("bob-b/inbox/3.", _raw(1, "Approved $2M.")),  # same message, recipient's copy
        (
            "bob-b/sent/1.",
            _raw(2, OUTLOOK_REPLY, frm="bob@enron.com", date="Thu, 15 Jun 2000 09:00:00 -0700 (PDT)"),
        ),  # fmt: skip
        ("bob-b/inbox/9.", _raw(3, "note", date="Mon, 1 Jan 1979 00:00:00 -0800 (PST)")),
        ("bob-b/inbox/10.", _raw(4, "> only a quote")),
        ("bob-b/inbox/11.", _raw(5, "bounce", frm="mailer-daemon@enron.com")),
    ]
    rows, counts, _ = build(items)
    assert counts["files_read"] == 7
    assert counts["unique_messages"] == 5
    assert counts["duplicate_copies"] == 2
    assert counts["dropped"] == {
        "auto_notification": 1,
        "date_outside_1997_2002": 1,
        "empty_after_cleaning": 1,
    }
    assert counts["kept"] == len(rows) == 2
    assert counts["kept_per_year"] == {"2000": 2}
    assert counts["own_text_words"] == sum(len(r["body"].split()) for r in rows)
    first, reply = rows
    assert first["mailboxes"] == ["alice-a", "bob-b"]
    assert first["folders"] == ["_sent_mail", "all_documents", "inbox"]
    assert first["date"] == datetime(2000, 3, 6, 18, tzinfo=UTC)
    assert reply["body"] == "Reduced to $1.5M, see below."
    assert "The board approved $2M" in reply["removed"]


def _row(doc_id, hour, minute=0, folders=("inbox",), body="Revised file attached.", day=24):
    return {
        "doc_id": doc_id, "date": datetime(2001, 7, day, hour, minute, tzinfo=UTC),
        "sender": "michael.tribolet@enron.com", "subject": "RE: DWR floating position (revised)",
        "body": body, "mailboxes": [doc_id[0] + "-x"], "folders": list(folders), "aliases": [],
        "to": [], "cc": [],
    }  # fmt: skip


def test_time_zone_shifted_copies_are_merged_into_the_sent_copy():
    rows = [_row("a1", 17, 26), _row("b2", 22, 26, folders=("sent",)), _row("c3", 3, 26, day=25)]
    (kept,) = merge_same_text(rows)
    assert kept["doc_id"] == "b2"  # the author's own copy
    assert kept["aliases"] == ["a1", "c3"]
    assert kept["mailboxes"] == ["a-x", "b-x", "c-x"]


def test_announcement_sent_to_several_lists_minutes_apart_is_one_message():
    a, b = _row("a1", 9), _row("b2", 9, 7)
    a["to"], b["to"] = ["all.houston@enron.com"], ["all.london@enron.com"]
    (kept,) = merge_same_text([a, b])
    assert kept["to"] == ["all.houston@enron.com", "all.london@enron.com"]


def test_other_text_stays_separate():
    assert len(merge_same_text([_row("a1", 9), _row("b2", 9, 7, body="Another text.")])) == 2


def test_same_text_days_apart_stays_separate():
    assert len(merge_same_text([_row("a1", 9, day=1), _row("b2", 9, day=8)])) == 2


def test_chain_of_copies_each_within_26_hours_is_one_cluster():
    rows = [_row("a1", 0, day=1), _row("b2", 20, day=1), _row("c3", 18, day=2)]
    assert len(merge_same_text(rows)) == 1


# Reply headers found left in the text on the full archive (about 3-4% of messages before the fix).
@pytest.mark.parametrize(
    "header",
    [
        "\tEnron Capital & Trade Resources Corp.\n\n\tFrom:  Marcy A Youngerman"
        "                           06/21/99 11:02 AM\n\nTo: Sara Shackleton/HOU/ECT@ECT\ncc:\n"
        "Subject: NYSEG",
        "From: Rob Bradley/ENRON@enronXgate on 07/30/2001 01:38 PM CDT\n"
        "To: Jeff Dasovich/NA/Enron@Enron\ncc: Pat Shortridge/Corp/Enron@Enron\n\nSubject: RE: ALEC",
        "Stephanie Piwetz   02/23/2001 12:28 PM\n\nTo: Kate Symes/PDX/ECT@PDX\ncc:\n\nSubject: deal",
        "To: Joan Veselack/Corp/Enron@ENRON\ncc:\n\nSubject: Re: CNR",
        'Date: Tue, 27 Oct 1998 12:35:23 -0500\nFrom: "JOHN G KLAUBERG" <JKLAUBER@LLGM.COM>\n'
        "To: esager2@ect.enron.com\nSubject: Marketing Arrangements",
        '                    "JASON PETERS"\n                    <PETEJ@andrews-        To:     '
        "<tana.jones@enron.com>\n                    kurth.com>             cc:\n"
        "                                           Subject:     ENA",
        "X-Mimeole: Produced By Microsoft Exchange V6.0.5762.3\nMIME-Version: 1.0\n"
        "Subject: FW: Your account expires",
        "\tHeather Kroll/ENRON@enronXgate 05/23/2001 10:25 AM \t   To: Gerald Nemec/HOU/ECT@ECT  cc:   "
        "Subject: RE: Revised Coal and Ash Agreements",
        '---------- Original Text ----------\n\nFrom: "Gerald Nemec", on 6/9/00 3:38 PM:',
        "At 01:29 PM 10/20/00 -0500, you wrote:",
        '"Dasovich, Jeff" wrote:',
        "Original Message:\nLouise.Kitchen@enron.com",
        "----Original Message Follows----",
    ],
)
def test_more_reply_header_shapes(header):
    c = clean_body("It's been changed to 263.00\n\nKate\n\n" + header + "\n\nOld question?")
    assert c.own == "It's been changed to 263.00\n\nKate"
    assert "Old question?" in c.removed


@pytest.mark.parametrize(
    ("folders", "reason"),
    [
        ({"calendar", "all_documents"}, "not_email_calendar_or_contacts"),
        ({"contacts"}, "not_email_calendar_or_contacts"),
        ({"personal", "sent"}, "private_or_personnel_folder"),
        ({"resumes"}, "private_or_personnel_folder"),
        ({"prc", "inbox"}, "private_or_personnel_folder"),
        ({"inbox", "california_issues"}, None),
    ],
)
def test_folder_rules(folders, reason):
    assert (
        drop_reason(
            date=D,
            sender="a@enron.com",
            subject="x",
            n_recipients=1,
            own_text="ok",
            folders=frozenset(folders),
        )  # fmt: skip
        == reason
    )


def test_memo_header_is_the_authors_text_not_a_quote():
    # Real shape: the Office of the Chief Executive memo on the retention and severance plan.
    body = (
        "To:  All US Domestic Employees\nFrom:  Office of the Chief Executive\n\n"
        "Earlier this week, we reached final resolution with the Creditors' Committee."
    )
    assert clean_body(body).own == body


def test_reply_header_with_names_only_but_a_sent_line_is_still_a_quote():
    body = "Agreed.\n\nFrom: Smith, John\nSent: Monday, May 7, 2001\nTo: Doe, Jane\n\nOld text."
    assert clean_body(body).own == "Agreed."


def test_owner_addresses_take_name_variants_but_not_assistants():
    sent = {
        "taylor-m": Counter({"mark.taylor@enron.com": 1928, ".taylor@enron.com": 428,
                             "e.taylor@enron.com": 53, "x.taylor@enron.com": 2}),
        "beck-s": Counter({"sally.beck@enron.com": 2518, "patti.thompson@enron.com": 152}),
    }  # fmt: skip
    owners = owner_addresses(sent)
    assert owners["taylor-m"]["address"] == "mark.taylor@enron.com"
    assert owners["taylor-m"]["aliases"] == [".taylor@enron.com", "e.taylor@enron.com"]  # not x.: 2 < 5
    assert owners["beck-s"]["aliases"] == []  # the assistant is another person


def test_build_rewrites_owner_aliases():
    items = [(f"vk-k/sent/{i}.", _raw(i, f"note {i}", frm="kaminski@enron.com")) for i in range(5)]
    items += [(f"vk-k/sent/{i}.", _raw(i, f"memo {i}", frm="vince.kaminski@enron.com")) for i in range(5, 15)]
    items = [(p.replace("vk-k", "kaminski-v"), r) for p, r in items]
    rows, counts, owners = build(items)
    assert {r["sender"] for r in rows} == {"vince.kaminski@enron.com"}
    assert owners["kaminski-v"]["aliases"] == ["kaminski@enron.com"]


def test_reply_header_after_several_blank_lines_is_still_a_quote():
    # Regression: the blank lines before the header made the memo check look at an empty block.
    body = (
        "Hope this helps.\n\n\nFrom: \tKean, Steven J.\nSent:\tMonday, November 12, 2001 3:09 PM\n"
        "To:\tVegas, Dennis\nSubject:\tFW: Customer letter\n\nplease provide your thoughts"
    )
    assert clean_body(body).own == "Hope this helps."


def test_notes_header_with_24_hour_time():
    body = (
        "Hurrah! Well done.\n\nTani Nath\n28/06/2000 16:51\nTo: Fernley Dyson\ncc:\n\n"
        "Subject: Helsinki\n\nOld."
    )
    assert clean_body(body).own == "Hurrah! Well done."


@pytest.mark.parametrize(
    "header",
    [
        "\tRobert Bruce@ENRON\nSent by: Robert Bruce@ENRON\n\t08/30/2000 02:14 PM\n\t\t \n"
        "\t\t To: Mark Taylor/HOU/ECT@ECT\n\t\t cc: \n\t\t Subject: Conference in Washington",
        "\tCarol St Clair@ECT\n2001/02/07 00:33\n\t\t\n\t\t To: Jane McBride/AP/Enron@ENRON\n"
        "\t\t Subject: Re: ISDA - Carol helping Tokyo",
    ],
)
def test_notes_header_with_sent_by_line_or_tokyo_date(header):
    c = clean_body("Maybe Sara should go as well.\n\n" + header + "\n\nOld text.")
    assert c.own == "Maybe Sara should go as well."


def test_owner_address_when_the_mailbox_joins_two_name_parts():
    owners = owner_addresses({"stclair-c": Counter({"carol.clair@enron.com": 1301})})
    assert owners["stclair-c"]["address"] == "carol.clair@enron.com"


def test_shared_mailbox_folders_are_ignored():
    items = [
        ("scott-s/all_documents/1.", _raw(1, "ETS legal advice.")),  # only in the mixed Notes folder
        ("scott-s/all_documents/2.", _raw(2, "Rockies book update.")),
        ("scott-s/inbox/2.", _raw(2, "Rockies book update.")),  # same message, Outlook folder
    ]
    rows, counts, _ = build(items)
    assert [r["body"] for r in rows] == ["Rockies book update."]
    assert rows[0]["folders"] == ["inbox"]
    assert counts["dropped_shared_mailbox_only"] == 1
