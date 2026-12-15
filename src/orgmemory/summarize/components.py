"""Answerer implementations. Owner: Memory and answers (role C).

Register new ones with @register("answerer", name). An answerer sees only the candidates it is given,
which are already limited to what the asker may read; it must cite doc_ids from them only.
"""

from __future__ import annotations

import re

from orgmemory.registry import register
from orgmemory.schemas import Answer, Candidate, QueryPlan, Resolution
from orgmemory.store import Store

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class ExtractiveAnswerer:
    """Starting point: the first sentence of the chosen version, with its source. M3 replaces it (#18)."""

    def __init__(self, store: Store) -> None:
        self.store = store

    def answer(self, plan: QueryPlan, resolution: Resolution, ranked: list[Candidate]) -> Answer:
        chosen = resolution.as_of if plan.intent == "as_of" else resolution.current
        if chosen is None:
            return Answer(found=False, sentences=[], resolution=resolution)
        body = self.store.messages[chosen.doc_id].body.strip()
        first = _SENTENCE.split(body, maxsplit=1)[0]
        return Answer(found=True, sentences=[(first, (chosen.doc_id,))], resolution=resolution)


@register("answerer", "extractive")
def make_extractive(store, cfg):
    return ExtractiveAnswerer(store)


@register("answerer", "m3")
def make_m3(store, cfg):
    from orgmemory.summarize.m3 import make_m3 as build  # torch only when M3 is chosen

    return build(store, cfg)
