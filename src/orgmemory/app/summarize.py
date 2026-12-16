"""POST /summarize: a summary of an uploaded meeting or document, with its decisions and tasks (#25).

    {"text": "...", "title": "..."}  ->  summary sentences, decisions, tasks

The summary comes from M3 with the prompt L6 trains on (`summarize/prompt.py`). A text longer than one
training example is cut into parts at line or sentence ends, each part is summarised on its own and the
sentences follow in the order of the text. Every sentence is checked against its part: `supported` is
false if the part does not hold enough of its words or lacks one of its numbers, so the UI can flag it.

Decisions and tasks are sentences of the text itself, found by cue words ("agreed to", "will send"). M3 was
never trained to extract them, so nothing here is generated: the list can miss one but cannot invent one.

The text is not stored and not added to the index. The audit event holds its length, never its content.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from orgmemory.llm import LLMError
from orgmemory.schemas import Principal
from orgmemory.summarize import cite
from orgmemory.summarize.m3 import ExtractiveGenerator, Generator, make_generator
from orgmemory.summarize.prompt import SYSTEM_SUMMARY, chat, summary_user

MAX_CHARS = 60_000  # about 10,000 words, an hour of speech
PART_WORDS = 1_000  # L6 prompts hold at most 1,700 Qwen tokens; transcripts have about 1.3 per word
MAX_NEW_TOKENS = 200
MAX_ITEMS = 20

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")
_NUMBER = re.compile(r"\d[\d,.]*\d|\d")
_DECISION = re.compile(
    r"\b(?:(?:we|they|council|board|committee|team|group|everyone)(?: have| has| all)? "
    r"(?:decided|agreed|approved|adopted|voted|resolved)"
    r"|(?:was|were|is|are|been) (?:approved|adopted|agreed|decided|rejected|postponed|cancelled|canceled)"
    r"|motion (?:carries|carried|passes|passed|fails|failed)|the decision is)\b",
    re.I,
)
_TASK = re.compile(
    r"\b(?:action item|(?:will|needs? to|has to|have to|must|please|going to) "
    r"(?:send|prepare|write|draft|review|check|call|contact|schedule|update|finish|complete|follow up|"
    r"report|submit|organi[sz]e|arrange|provide|look into|set up|talk to)"
    r"|by (?:mon|tues|wednes|thurs|fri)day)\b",
    re.I,
)
_NOT_YET = re.compile(r"\b(?:not|never|if|whether|should we|could we)\b|n't\b|\?$", re.I)


class SummarizeIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    title: str = Field(default="", max_length=300)


def sentences(text: str) -> list[str]:
    return [s for s in (" ".join(p.split()) for p in _SENTENCE.split(text)) if s]


def split_parts(text: str, max_words: int = PART_WORDS) -> list[str]:
    """Consecutive parts of at most `max_words` words, cut between sentences where there are any."""
    parts: list[list[str]] = [[]]
    size = 0
    for sentence in sentences(text):
        words = sentence.split()
        for i in range(0, len(words), max_words):  # a transcript may have no punctuation at all
            piece = words[i : i + max_words]
            if size and size + len(piece) > max_words:
                parts.append([])
                size = 0
            parts[-1].append(" ".join(piece))
            size += len(piece)
    return [" ".join(p) for p in parts if p]


def supported(sentence: str, source: str) -> bool:
    """The source holds enough of the sentence's words and every number in it."""
    numbers = set(_NUMBER.findall(sentence))
    return cite.support(sentence, source) >= cite.TAU_CITE and numbers <= set(_NUMBER.findall(source))


def find_items(text: str, cue: re.Pattern[str], limit: int = MAX_ITEMS) -> list[str]:
    """Sentences of the text with the cue; questions, conditions and negations are left out."""
    found = (s for s in sentences(text) if cue.search(s) and not _NOT_YET.search(s))
    return list(dict.fromkeys(found))[:limit]


def summarize_text(text: str, generator: Generator) -> dict[str, Any]:
    parts = split_parts(text)
    if isinstance(generator, ExtractiveGenerator):  # no model: the opening sentences, the Lead-3 baseline
        outputs = [" ".join(sentences(part)[:3]) for part in parts]
    else:
        prompts = [chat(SYSTEM_SUMMARY, summary_user(part)) for part in parts]
        outputs = [generator.generate([p], MAX_NEW_TOKENS)[0] for p in prompts]
    summary = [
        {"text": s, "supported": supported(s, part)}
        for part, output in zip(parts, outputs, strict=True)
        for s in sentences(output)
    ]
    return {
        "summary": summary,
        "decisions": find_items(text, _DECISION),
        "tasks": find_items(text, _TASK),
        "parts": len(parts),
    }


def make_router(
    *,
    principal: Callable[[str | None], Principal],
    pipeline: Callable[[], Any],
    config: Callable[[], dict],
    audit: Callable[[dict], None],
) -> APIRouter:
    """The router `app/api.py` mounts; it gets the API's own persona check, pipeline and audit log."""
    router = APIRouter()
    built: list[Generator] = []

    def generator() -> Generator:
        shared = getattr(pipeline().answerer, "generator", None)  # M3 is loaded once for both endpoints
        if shared is not None:
            return shared
        if not built:
            built.append(make_generator(config()))
        return built[0]

    @router.post("/summarize")
    def summarize(body: SummarizeIn, x_persona: str | None = Header(default=None)) -> dict:
        who = principal(x_persona)
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="the text is empty")
        try:
            result = summarize_text(body.text, generator())
        except (LLMError, ImportError) as e:
            raise HTTPException(status_code=503, detail="the summary model is not available") from e
        if config().get("access", {}).get("audit", True):
            audit(
                {
                    "endpoint": "summarize",
                    "user": who.user_id,
                    "role": who.role,
                    "chars": len(body.text),
                    "parts": result["parts"],
                }
            )
        return {"title": body.title, **result}

    return router
