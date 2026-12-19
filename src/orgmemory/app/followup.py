"""Short follow-up questions read with the previous question of the same conversation.

    followup("When was it changed?", ["Who sends the TW OBA spreadsheet?"])
        -> "Who sends the TW OBA spreadsheet? When was it changed?"
    followup("Who approved the Koch Hydrocarbon trading request?", [...])  -> unchanged (stands alone)

A question counts as a follow-up only when it is short and leans on the earlier one: it starts with a
connective ("and", "what about") or refers back with a pronoun ("it", "that", "they"). Everything else
is asked as written, so a new topic never drags the old question into the search. The conversation
lives in the browser; the server keeps nothing between requests.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

MAX_WORDS = 9
MAX_CONTEXT_CHARS = 2000

_WORD = re.compile(r"[a-z']+")
_OPENERS = (
    ("and",),
    ("also",),
    ("so",),
    ("but",),
    ("then",),
    ("what", "about"),
    ("how", "about"),
    ("and", "what"),
    ("and", "when"),
    ("and", "who"),
)
_BACK_REFERENCES = frozenset(
    "it its that this those these they them their he him his she her there same earlier previous".split()
)


def is_followup(question: str) -> bool:
    words = _WORD.findall(question.lower().replace("’", "'"))
    if not words or len(words) > MAX_WORDS:
        return False
    if any(tuple(words[: len(o)]) == o for o in _OPENERS):
        return True
    return any(w in _BACK_REFERENCES for w in words)


def followup(question: str, context: Sequence[str] | None) -> str:
    """The question to search with: the previous question plus this one when this one is a follow-up."""
    previous = next((c.strip() for c in reversed(context or []) if c and c.strip()), "")
    if not previous or not is_followup(question):
        return question
    previous = previous[:MAX_CONTEXT_CHARS]
    if previous[-1] not in "?.!":
        previous += "?"
    return f"{previous} {question.strip()}"
