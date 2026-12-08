"""Unit tests for the Enron reader. The fixture is a tiny hand-made maildir, used only to test code."""

import csv
import json

import pytest

from orgmemory.ingest import enron_stats
from orgmemory.ingest.enron import iter_csv, iter_maildir, normalize_path, normalize_subject, parse_message

TEMPLATE = """Message-ID: <{mid}.JavaMail.evans@thyme>
Date: {date}
From: {frm}
To: {to}
Subject: {subj}
Mime-Version: 1.0
Content-Type: text/plain; charset=us-ascii
Content-Transfer-Encoding: 7bit
X-From: x
X-To: x
X-Folder: x
X-Origin: x

{body}
"""

ORIG = dict(mid=1, date="Mon, 6 Mar 2000 10:00:00 -0800 (PST)", frm="alice@enron.com",
            to="bob@enron.com,\n\tcarol@enron.com", subj="Pipeline budget",
            body="The board approved $2M for phase 1.")
REPLY = dict(mid=2, date="Thu, 15 Jun 2000 09:00:00 -0700 (PDT)", frm="bob@enron.com",
             to="alice@enron.com", subj="RE: Pipeline budget",
             body="Reduced to $1.5M.\n\n -----Original Message-----\nThe board approved $2M for phase 1.")
BAD_DATE = dict(mid=3, date="Mon, 1 Jan 1979 00:00:00 -0800 (PST)", frm="carol@enron.com",
                to="carol@enron.com", subj="", body="note to self")

FILES = {
    "alice-a/_sent_mail/1.": ORIG,
    "alice-a/all_documents/7.": ORIG,  # same message, second folder
    "bob-b/inbox/3.": ORIG,  # same message, recipient's copy
    "bob-b/sent/1.": REPLY,
    "carol-c/notes_inbox/1.": BAD_DATE,
}


@pytest.fixture
def maildir(tmp_path):
    root = tmp_path / "maildir"
    for rel, fields in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(TEMPLATE.format(**fields))
    return root


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("RE: FW: Re[2]: Pipeline  budget ", "pipeline budget"),
        ("Fwd: Q3 plan", "q3 plan"),
        ("Rebate: terms", "rebate: terms"),
        ("", ""),
    ],
)
def test_normalize_subject(raw, expected):
    assert normalize_subject(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["allen-p/_sent_mail/1.", "allen-p/_sent_mail/1", "allen-p\\_sent_mail\\1.", "/allen-p/_sent_mail/1./"],
)
def test_normalize_path(raw):
    # CSV keeps the trailing dot, Windows drops it on extraction: both must give one path
    assert normalize_path(raw) == "allen-p/_sent_mail/1"


def test_parse_headers(maildir):
    msgs = {m.path: m for m in iter_maildir(maildir.parent)}  # parent folder also accepted
    m = msgs["alice-a/_sent_mail/1"]
    assert (m.user, m.folder, m.is_sent) == ("alice-a", "_sent_mail", True)
    assert m.date.year == 2000 and m.date.month == 3
    assert m.to == ("bob@enron.com", "carol@enron.com")
    assert msgs["bob-b/sent/1"].is_reply and msgs["bob-b/sent/1"].has_quoted_text
    assert m.content_key() == msgs["bob-b/inbox/3"].content_key()
    assert m.doc_id == msgs["bob-b/inbox/3"].doc_id and len(m.doc_id) == 32


def test_doc_id_same_across_sources():
    raw = TEMPLATE.format(**ORIG)
    from_csv = parse_message(raw, "alice-a/_sent_mail/1.")
    from_windows = parse_message(raw, "alice-a\\_sent_mail\\1")
    assert from_csv.path == from_windows.path == "alice-a/_sent_mail/1"
    assert from_csv.doc_id == from_windows.doc_id


def test_stats(maildir, tmp_path):
    out = tmp_path / "out"
    assert enron_stats.main(["--maildir", str(maildir), "--top", "2", "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert (s["files"], s["unique_messages"], s["duplicate_copies"], s["mailboxes"]) == (5, 3, 2, 3)
    assert (s["date_outliers"], s["reply_subject"], s["with_quoted_text"], s["empty_subject"]) == (1, 1, 1, 1)
    assert s["subjects_seen_2plus"] == 1
    # bob and alice both sent 1; bob has more unique messages, so he ranks first
    assert s["selected_users"] == ["bob-b", "alice-a"]
    assert s["selected_unique_messages"] == 2
    assert (out / "selected_users.txt").read_text() == "bob-b\nalice-a\n"
    assert "| 1 | bob-b |" in (out / "top_users.md").read_text()


def test_csv_matches_maildir_in_any_order(maildir, tmp_path):
    path = tmp_path / "emails.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "message"])
        for rel in reversed(list(FILES)):  # sent copy comes after the all_documents copy
            w.writerow([rel, (maildir / rel).read_text()])
    from_dir, _ = enron_stats.collect(iter_maildir(maildir), top=3)
    from_csv, _ = enron_stats.collect(iter_csv(path), top=3)
    assert from_csv == from_dir


def test_one_malformed_address_keeps_the_rest_of_the_header():
    # Newer Python security releases parse addresses strictly and would drop this whole To: line.
    # The frozen split was built with the lenient behaviour, so it must not depend on the patch version.
    to = 'bob@enron.com, <"judy.judyhowe"@hotmail.com@enron.com>,\n\tcarol@enron.com'
    m = parse_message(TEMPLATE.format(**{**ORIG, "to": to}), "alice-a/_sent_mail/1")
    assert "bob@enron.com" in m.to and "carol@enron.com" in m.to
