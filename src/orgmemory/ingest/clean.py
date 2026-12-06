"""Cleaning rules for one Enron message: what is the author's own text, and should it be kept at all.

Pure functions, no I/O: ``build_clean`` applies them to the archive and counts every decision.

Own text = the body without quoted replies, forwarded blocks, the Enron legal disclaimer and the
contact block of the signature. Everything removed is returned too, because thread linking (#2)
matches a reply's quoted text against its parent's own text.
"""

from __future__ import annotations

import quopri
import re
from dataclasses import dataclass
from datetime import datetime

YEARS = range(1997, 2003)  # plausible Enron dates; the archive also holds 1979 and 2044
MAX_RECIPIENTS = 50  # larger lists are announcements, not conversations

# Start of a quoted or forwarded block. Everything from the first match on is not the author's text.
_QUOTE_START = re.compile(
    r"(-{2,}\s*original (?:message|text)(?: follows)?\s*-{2,}"  # Outlook; "Original Text" from outside
    # clients; "----Original Message Follows----"
    r"|^[ \t-]*original message\s*(?:-{2,}|:[ \t]*$)"  # " Original Message-----", "Original Message:"
    r"|^[^\n]{1,80}?\d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]m)?"
    r"[ \t]+to:[^\n]{0,1000}?\s(?:cc|subject):"
    # a Notes header flattened to one line: "Heather Kroll/ENRON@enronXgate 05/23/2001 10:25 AM  To: ... cc:"
    r"|^[^\n]{3,80}\bwrote:[ \t]*$(?!\s*^[ \t]*>)"  # "At 01:29 PM 10/20/00 -0500, you wrote:" over an
    # unprefixed quote; over ">" lines inline answers may follow, so only the line goes (_ATTRIBUTION)
    r"|-{3,}\s*forwarded by"  # Lotus Notes forward
    r"|^\s*from:[^\n]*\n\s*(?:sent|date):"  # Outlook header block without the dashes
    r"|^[^\n]{1,60}(?:@[a-z]+|/[a-z]+/[a-z]+)\s*\n(?:[ \t]*sent by:[^\n]*\n)?"
    r"\s*(?:\d{1,2}/\d{1,2}/\d{2,4}|\d{4}/\d{1,2}/\d{1,2}) \d{1,2}:\d{2}"  # Notes: "Kay Mann@ENRON" or
    # "Tana Jones/HOU/ECT" above the reply date, maybe with a "Sent by:" line between; Tokyo writes
    # the date as 2001/02/07
    r"|^[^\n.?!:;,]{2,60}\n[ \t]*\d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]m)?\s*$"
    # or a bare name: "Gerald Nemec" directly above "04/10/2000 01:37 PM" (or "28/06/2000 16:51")
    r"|^[^\n]{1,80}\son \d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}(?::\d{2})?\s?[ap]m(?:\s+[a-z]{2,4})?\s*$"
    # "Rob Bradley/ENRON@enronXgate on 07/30/2001 01:38 PM CDT"
    r"|^[^\n]{1,60}?\s{2,}\d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}(?::\d{2})?\s?[ap]m(?:\s+[a-z]{2,4})?\s*$"
    # "Stephanie Piwetz   02/23/2001 12:28 PM", "From:  Marcy A Youngerman      06/21/99 11:02 AM"
    r"|^\s*(?:\d{1,2}/\d{1,2}/\d{2,4}|\d{4}/\d{1,2}/\d{1,2}) \d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]m)?"
    r"(?:\s+[a-z]{2,4})?\s*$"  # Notes reply date on its own line
    r"|^[ \t]*(?:to|cc|from|date|sent):[^\n]*\n(?:[^\n:]*\n){0,3}[ \t]*(?:to|cc|bcc|from|date|sent|subject):"
    # a block of two header lines ("To: ... / cc:"), allowing wrapped recipient lines in between
    r"|^(?:[ \t]{10,}[^\n]*\n)?[^\n]*\S\s{3,}to:[^\n]*\n[^\n]*\s{3,}cc:"  # Notes column layout:
    # name and address left (from an indented line above), To:/cc: right
    r"|^[ \t]*(?:x-[\w-]+|mime-version|content-type|content-transfer-encoding|received|message-id):"
    r"[^\n]*\n[ \t]*(?:x-[\w-]+|mime-version|content-type|content-transfer-encoding|received|"
    r"message-id|subject|from|to|date):)",  # raw MIME headers of a forwarded message
    re.I | re.M,
)

# Folders whose items are not e-mail, or are private or sensitive personnel material. A message in
# any of them is excluded even if it also sits in another folder: the owner filed it as such.
NON_MAIL_FOLDERS = frozenset({"calendar", "contacts", "tasks"})
PRIVATE_FOLDERS = frozenset(
    {
        "personal", "personal_addresses", "private_folders", "passwords", "brokerage_accounts",
        "humor", "funny", "fun_emails", "junk_mail", "cousins", "girls", "boat", "mehpictures",
        "resume", "resumes", "resumes_for_recruiting", "prc", "performance_management", "evaluation",
        "compensation", "compensation_and_benefits", "hr_data", "personnel_issues", "time_off",
    }
)  # fmt: skip
# The standard Enron footer and similar legal boilerplate: cut from here to the end.
_DISCLAIMER = re.compile(
    r"(^\s*\*{10,}\s*\n(?=[^\n]*\n?[^\n]*(?:property of enron|confidential|intended recipient))"
    r"|^\s*this (?:e-?mail|message|communication)[^\n]{0,80}"
    r"(?:property of enron|confidential|intended (?:only )?for)"
    r"|^\s*the information contained in this (?:e-?mail|message|communication|transmission))",
    re.I | re.M,
)
# Another firm's legal footer ("This e-mail is sent by a law firm ... If you are not the intended
# recipient"). Cut only near the end: a "PRIVILEGED AND CONFIDENTIAL" heading opens real legal memos.
_FOOTER = re.compile(
    r"^[ \t+*=_-]*(?:(?:confidentiality|privacy|legal) notice\b|notice:|"  # "++++CONFIDENTIALITY NOTICE++++"
    r"(?:this|the) (?:e-?mail|message|communication|transmission|information)\b)"
    r"[\s\S]{0,300}?(?:intended recipient|privileged|confidential|sole use|"
    r"received this (?:e-?mail|message|communication|transmission) in error)",
    re.I | re.M,
)
MAX_FOOTER = 1500  # characters from the footer's start to the end of the text
_SIG_DELIMITER = re.compile(r"^--\s*$", re.M)
# A line that belongs to a contact block: phone, fax, address, e-mail, company name.
_CONTACT_LINE = re.compile(
    r"(\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}"  # phone or fax number
    r"|\b(?:phone|tel|fax|cell|mobile|pager)\b"
    r"|\b[\w.-]+@[\w.-]+\.\w+\b"  # e-mail address
    r"|\b(?:suite|street|st\.|ave\.?|avenue|smith street|houston,? t(?:x|exas)|p\.?\s?o\.? box)\b"
    r"|\benron\b[^\n]{0,40}\b(?:corp|north america|wholesale|energy services|broadband|capital)"
    r"|\beb\s?\d{3,4}[a-z]?\b|\b\d{1,2}(?:st|nd|rd|th) floor\b|\b\d{3,5} smith\b"  # Enron Building
    r"|,\s*[a-z]{2}\s+\d{5}(?:-\d{4})?\b"  # "Houston, TX 77002"
    r"|^\s*[-*_=~]{3,}\s*$"  # separator line
    r"|^\s*-\s*\S[^\n]*\.(?:xlsx?|docx?|pdf|pptx?|zip|txt|rtf|wpd|jpg|gif)\s*$"  # " - Index returns.xls"
    r"|sent from my blackberry|blackberry\.net)",
    re.I,
)
_MAX_SIG_LINES = 8

_AUTO_SENDERS = re.compile(
    r"^(?:no\.address|mailer-daemon|postmaster|outlook\.team|exchange\.administrator|"
    r"announcements?\.enron|enron\.announcements?|arsystem|perfmgmt|ecthou-?domcn|"
    r"[\w.-]*(?:noreply|no-reply|donotreply|do-not-reply))@",
    re.I,
)
_AUTO_SUBJECT = re.compile(
    r"^\s*(?:out of (?:the )?office|automatic reply|auto(?:matic)?[- ]?response|undeliverable|"
    r"delivery (?:status )?(?:notification|failure)|returned mail|mail delivery|"
    r"read:|not read:|delivered:|synchroni[sz]ation log)",
    re.I,
)


@dataclass(frozen=True)
class Cleaned:
    own: str  # the author's own text
    removed: str  # quoted/forwarded text, disclaimer and signature contact block, in that order


_ATTRIBUTION = re.compile(r"^[^\n]{3,80}\bwrote:\s*$", re.I)  # "Mark Taylor wrote:" above a quote
_ADDRESS_OR_TIME = re.compile(r"@|/[a-z]+/|\d{1,2}:\d{2}|^\s*(?:sent|date):", re.I | re.M)


def is_memo_header(block: str) -> bool:
    """A memo's own "To: All Employees / From: Office of the Chairman" lines, not a quoted reply.

    A reply header always carries an address (@, Notes "/HOU/ECT") or a time or a Sent/Date line;
    a memo header names people or groups only. ``block`` is the header up to the first blank line.
    """
    block = block.strip()
    return bool(block) and not _ADDRESS_OR_TIME.search(block)


def split_quoted(body: str) -> tuple[str, str]:
    """(own, quoted): cut at the first reply/forward marker and drop '>'-quoted lines."""
    m = next(
        (
            x
            for x in _QUOTE_START.finditer(body)
            if not (x.group(0).lstrip()[:3].lower() in ("to:", "cc:", "fro")
                    and is_memo_header(body[x.start():].lstrip().split("\n\n", 1)[0]))
        ),
        None,
    )  # fmt: skip
    head, quoted = (body[: m.start()], body[m.start() :]) if m else (body, "")
    kept, angle = [], []
    for line in head.splitlines():
        (angle if line.lstrip().startswith(">") or _ATTRIBUTION.match(line) else kept).append(line)
    if angle:
        quoted = "\n".join(angle) + ("\n" + quoted if quoted else "")
    return "\n".join(kept), quoted


def strip_disclaimer(text: str) -> tuple[str, str]:
    near_end = (f for f in _FOOTER.finditer(text) if len(text) - f.start() <= MAX_FOOTER)
    footers = (f for f in near_end if text[: f.start()].strip())  # own text comes first
    m = _DISCLAIMER.search(text) or next(footers, None)
    return (text[: m.start()], text[m.start() :]) if m else (text, "")


def strip_signature(text: str) -> tuple[str, str]:
    """Remove a "-- " signature, or a trailing block of at most 8 contact lines (phone, address...).

    Conservative on purpose, because an over-eager rule eats short real answers:
      * a name on its own line ("Thanks, Kay") is kept, the sign-off is part of what the author wrote;
      * a sentence that mentions a number ("The number is 877-936-0171.") is not a contact line;
      * a message made only of "contact lines" is left whole: there is no signature without a message.
    """
    m = _SIG_DELIMITER.search(text)
    if m and text[: m.start()].strip():
        return text[: m.start()].rstrip(), text[m.start() :]
    lines = text.rstrip().splitlines()
    i = len(lines)
    while i > 0 and len(lines) - i < _MAX_SIG_LINES:
        line = lines[i - 1]
        if line.strip() and not is_contact_line(line):
            break
        i -= 1
    kept = lines[:i]
    if i == len(lines) or not any(x.strip() for x in kept):
        return text, ""
    if not any(is_contact_line(x) for x in lines[i:]):
        return text, ""
    return "\n".join(kept).rstrip(), "\n".join(lines[i:])


_PROSE_WORD = re.compile(r"(?<![\w@.])[a-z]+(?![\w@.])")
_BLACKBERRY = re.compile(r"sent from my blackberry|blackberry\.net", re.I)


def is_contact_line(line: str) -> bool:
    """Phone, address, e-mail, company or attachment line, and not a sentence.

    A sentence is told by its lower-case words: "713-853-5620 (phone)" has one, "Do you have a phone
    number? thanks" has six. Two or more and the line is the author's text.
    """
    if _BLACKBERRY.search(line):
        return True
    return bool(_CONTACT_LINE.search(line)) and len(_PROSE_WORD.findall(line)) < 2


_QP_SIGNS = re.compile(r"=\n|=(?:20|09|3D|01)")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def decode_quoted_printable(body: str) -> str:
    """Undo quoted-printable that the headers did not declare ("=20", "=09", soft "=" line breaks).

    Some CMU messages say 7bit but carry quoted-printable text. Decoded only when at least two signs
    of it appear, so a lone "=" in "x=5" is left alone.
    """
    if len(_QP_SIGNS.findall(body)) < 2:
        return body
    decoded = quopri.decodestring(body.encode("utf-8")).decode("utf-8", errors="replace")
    return _CONTROL.sub("", decoded)


def _tidy(text: str) -> str:
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_body(body: str) -> Cleaned:
    own, quoted = split_quoted(decode_quoted_printable(body.replace("\r\n", "\n")))
    own, disclaimer = strip_disclaimer(own)
    own, signature = strip_signature(_tidy(own))
    removed = "\n".join(p for p in (quoted, disclaimer, signature) if p.strip())
    return Cleaned(own=_tidy(own), removed=removed.strip())


def is_auto_notification(sender: str, subject: str) -> bool:
    return bool(_AUTO_SENDERS.match(sender or "") or _AUTO_SUBJECT.match(subject or ""))


def drop_reason(
    *,
    date: datetime | None,
    sender: str,
    subject: str,
    n_recipients: int,
    own_text: str,
    folders: frozenset[str] = frozenset(),
) -> str | None:
    """Why a message leaves the corpus, or None to keep it. Checked in this order, first match wins."""
    if folders & NON_MAIL_FOLDERS:
        return "not_email_calendar_or_contacts"
    if folders & PRIVATE_FOLDERS:
        return "private_or_personnel_folder"
    if date is None or date.year not in YEARS:
        return "date_outside_1997_2002"
    if n_recipients > MAX_RECIPIENTS:
        return "more_than_50_recipients"
    if is_auto_notification(sender, subject):
        return "auto_notification"
    if not own_text.strip():
        return "empty_after_cleaning"
    return None
