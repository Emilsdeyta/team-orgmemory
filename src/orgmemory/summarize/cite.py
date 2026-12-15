"""Citation alignment for M3 output (ARCHITECTURE §5, step 8).

The model answers in the L5 format: sentences followed by ``[n]``, or exactly ``NOT_FOUND``.
`parse` reads that; `align` checks every sentence against the sources: a cited source is kept if it
holds at least ``tau`` of the sentence's content words, otherwise the sentence moves to the source
that holds most of them, and a sentence no source supports keeps no citation (the UI flags it).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from orgmemory.summarize.prompt import NOT_FOUND

TAU_CITE = 0.3  # L5 train: 87% of gold answer sentences reach it, a non-gold chunk 26%
_WORD = re.compile(r"[a-z][a-z'-]{2,}")
_MARKS = re.compile(r"((?:\s*\[\d+\])+)")
_NUMBER = re.compile(r"\d+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in ENGLISH_STOP_WORDS}


def is_not_found(output: str) -> bool:
    """The refusal, also when the model wraps it in punctuation or repeats it."""
    return output.strip().strip(".!\"'`").upper().startswith(NOT_FOUND)


def parse(output: str, n_sources: int) -> list[tuple[str, tuple[int, ...]]] | None:
    """Sentences with the 0-based sources they cite; None for ``NOT_FOUND``.

    A marker belongs to the sentence it follows; numbers outside 1..n_sources are dropped.
    """
    if is_not_found(output):
        return None
    out: list[tuple[str, tuple[int, ...]]] = []
    parts = _MARKS.split(output.strip())
    for i in range(0, len(parts), 2):
        text = " ".join(parts[i].split())
        marks = parts[i + 1] if i + 1 < len(parts) else ""
        cited = tuple(dict.fromkeys(int(n) - 1 for n in _NUMBER.findall(marks) if 1 <= int(n) <= n_sources))
        sentences = [s for s in _SENTENCE.split(text) if s.strip()]
        if not sentences:
            if cited and out:  # "... [1] [2]" split into two marker groups
                prev, ids = out[-1]
                out[-1] = (prev, tuple(dict.fromkeys(ids + cited)))
            continue
        out += [(s, ()) for s in sentences[:-1]]
        out.append((sentences[-1], cited))
    return out


def support(sentence: str, source: str) -> float:
    """Share of the sentence's content words that the source holds."""
    words = content_words(sentence)
    return len(words & content_words(source)) / len(words) if words else 0.0


def align(
    sentences: Sequence[tuple[str, tuple[int, ...]]], sources: Sequence[str], tau: float = TAU_CITE
) -> list[tuple[str, tuple[int, ...], bool]]:
    """(sentence, sources it cites after the check, supported)."""
    out = []
    for sentence, cited in sentences:
        scores = [support(sentence, s) for s in sources]
        kept = tuple(i for i in cited if scores[i] >= tau)
        if not kept and scores:
            best = max(range(len(scores)), key=lambda i: (scores[i], -i))
            kept = (best,) if scores[best] >= tau else ()
        out.append((sentence, kept, bool(kept)))
    return out
