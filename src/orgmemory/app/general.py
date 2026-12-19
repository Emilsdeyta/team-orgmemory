"""Answers from the model's general knowledge, for the live product only (`answer.general_fallback`).

The mail is always searched first. Only when nothing readable answers the question does the model get
it again, without any e-mail, and with the date, the time and who is asking. It is told to reply
NOT_FOUND to anything about the company itself, since with no mail it can only guess there; that reply
becomes the usual "not found". The UI labels every general answer as not based on the mail.

A question about the time or the date skips the search: the mail cannot know today's date.
The evaluation configs leave the flag off, so no reported number depends on this module.
"""

from __future__ import annotations

import re
from datetime import datetime

from orgmemory.app.smalltalk import _fold

NOT_FOUND = "NOT_FOUND"
MAX_NEW_TOKENS = 200

_CLOCK = re.compile(
    r"\b(what time is it|what's the time|whats the time|current time|time now|time is it now|"
    r"what day is it|what day is today|today'?s date|date today|"
    r"saat necedir|saat nece|indi saat|bu gun ayin|bugun ayin|bu gunun tarixi|bugunun tarixi|"
    r"bu gun hansi gundur|bugun hansi gundur|"
    r"который час|сколько времени|какое сегодня|какой сегодня день|сегодняшняя дата)\b"
)

_SYSTEM = (
    "You are OrgMemory, an assistant for the staff of a company. Today is {weekday} {day}, local time "
    "{clock}. The user is {name}{title}.{company} You were given no company e-mails for this question, "
    "so beyond that you know nothing about the company's own projects, deals, contracts, budgets, prices, "
    "meetings, staff, decisions or messages. If the question asks about any of those, reply with exactly "
    "NOT_FOUND and nothing else. Otherwise answer briefly and plainly from general knowledge, in the "
    "language of the question."
)


def is_clock_question(text: str) -> bool:
    """True for "what time is it", "what is today's date" and the same in Azerbaijani and Russian."""
    return len(text) <= 80 and _CLOCK.search(_fold(text)) is not None


def messages(
    question: str, now: datetime, name: str, title: str = "", company: str = ""
) -> list[dict[str, str]]:
    system = _SYSTEM.format(
        weekday=now.strftime("%A"),
        day=now.strftime("%d %B %Y").lstrip("0"),
        clock=now.strftime("%H:%M"),
        name=name or "a member of staff",
        title=f" ({title})" if title else "",
        company=f" About the company: {company.strip()}" if company.strip() else "",
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def general_answer(
    generator, question: str, now: datetime, name: str, title: str = "", company: str = ""
) -> str | None:
    """The model's reply, or None when it says NOT_FOUND or says nothing. `company` is a short profile
    from the config (`answer.company`), so "what does our company do" has an answer."""
    text = generator.generate([messages(question, now, name, title, company)], MAX_NEW_TOKENS)[0].strip()
    if not text or NOT_FOUND in text.upper().replace(" ", "_"):
        return None
    return text
