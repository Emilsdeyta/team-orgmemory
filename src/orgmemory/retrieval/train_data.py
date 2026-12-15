"""Training examples for M1 and M2 from the L1-L4 labels (issues #14 and #15).

The labels cite messages by doc_id and carry whole bodies; the index and both models see *chunks*
("YYYY-MM-DD | sender | subject" + a window of at most 256 tokens, #4). Here every Enron text is therefore
read from the chunk table, so training and serving use the same format:

  * a message is represented by its chunk that shares most words with the query (ties: the first);
  * L2 (subject -> body) drops the subject from the header: it would give the answer away;
  * L3 comes from QMSum, has no header or date, and is used as it is.

No example is invented: positives and negatives are the ones the label build checked against the split
and the leakage guard (#11). Nothing here reads a question file.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from orgmemory.labels.temporal import format_time_tag
from orgmemory.retrieval.components import tokens

M2_VARIANTS = ("m2_text", "m2_time")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def subsample(rows: Sequence[Any], n: int | None, seed: int) -> list[Any]:
    """A seeded sample of `n` rows in file order (all of them if `n` is None or too large)."""
    if n is None or n >= len(rows):
        return list(rows)
    return [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), n))]


class ChunkTexts:
    """Chunk texts of the messages the labels cite, from the chunk table."""

    def __init__(self, by_doc: Mapping[str, Sequence[str]]) -> None:
        self._by_doc = {d: list(texts) for d, texts in by_doc.items()}

    @classmethod
    def load(cls, path: str | Path, doc_ids: Iterable[str]) -> ChunkTexts:
        wanted = set(doc_ids)
        by_doc: dict[str, list[str]] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["doc_id"] in wanted:
                    by_doc.setdefault(row["doc_id"], []).append(row["text"])
        missing = wanted - by_doc.keys()
        if missing:
            raise ValueError(
                f"{path}: {len(missing)} messages cited by the labels have no chunk, e.g. {min(missing)}; "
                "build the chunks and the labels from the same messages"
            )
        return cls(by_doc)

    def best(self, doc_id: str, query: str) -> str:
        """The message's chunk that shares most words with `query`; the first one on a tie."""
        texts = self._by_doc[doc_id]
        if len(texts) == 1:
            return texts[0]
        words = tokens(query)
        return max(texts, key=lambda t: len(words & tokens(t)))  # max keeps the first of equals

    def first(self, doc_id: str) -> str:
        return self._by_doc[doc_id][0]


def without_subject(chunk_text: str) -> str:
    """The chunk with an empty subject in its header ("date | sender | ")."""
    header, sep, body = chunk_text.partition("\n")
    parts = header.split(" | ", 2)
    return f"{parts[0]} | {parts[1]} | {sep}{body}" if len(parts) == 3 else chunk_text


def cited_doc_ids(l1: Iterable[dict], l2: Iterable[dict] = (), l4: Iterable[dict] = ()) -> set[str]:
    ids: set[str] = set()
    for r in l1:
        ids.add(r["pos_doc_id"])
        ids.update(r["neg_doc_ids"])
    ids.update(r["pos_doc_id"] for r in l2)
    for r in l4:
        ids.add(r["pos_doc_id"])
        ids.update(n["doc_id"] for n in r["negatives"])
    return ids


# ------------------------------------------------------------------------------------------ M1


def m1_datasets(
    l1: Sequence[dict],
    l2: Sequence[dict],
    l3: Sequence[dict],
    chunks: ChunkTexts,
    *,
    clusters: Mapping[str, str] | None = None,
    hard_negatives_top: int = 50,
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Rows per label set: L1 and L3 {query, positive, negative}, L2 {query, positive}.

    One hard negative per pair, drawn from its `hard_negatives_top` best. In-batch negatives do the
    rest, so two pairs with near-identical positives would be false negatives of each other: only the
    first pair of a near-duplicate cluster is kept in L2, and the batch sampler keeps equal texts apart.
    """
    rng = random.Random(seed)
    clusters = clusters or {}
    out: dict[str, list[dict[str, str]]] = {"l1": [], "l2": [], "l3": []}

    seen: set[tuple[str, str]] = set()
    for r in l1:
        key = (r["query"], clusters.get(r["pos_doc_id"], r["pos_doc_id"]))
        if key in seen or not r["neg_doc_ids"]:
            continue
        seen.add(key)
        neg = rng.choice(r["neg_doc_ids"][:hard_negatives_top])
        out["l1"].append(
            {
                "query": r["query"],
                "positive": chunks.best(r["pos_doc_id"], r["query"]),
                "negative": chunks.best(neg, r["query"]),
            }
        )

    seen_bodies: set[str] = set()
    for r in l2:
        cluster = clusters.get(r["pos_doc_id"], r["pos_doc_id"])
        if cluster in seen_bodies:
            continue
        seen_bodies.add(cluster)
        out["l2"].append({"query": r["query"], "positive": without_subject(chunks.first(r["pos_doc_id"]))})

    for r in l3:
        if r["neg_texts"]:
            out["l3"].append(
                {"query": r["query"], "positive": r["pos_text"], "negative": rng.choice(r["neg_texts"])}
            )
    return out


# ------------------------------------------------------------------------------------------ M2


@dataclass(frozen=True)
class Passage:
    """A chunk and, for Enron, the time tag of its message against the question's window."""

    text: str
    time_tag: str | None = None

    def render(self, variant: str) -> str:
        return passage_text(self.text, self.time_tag, variant)


@dataclass(frozen=True)
class RankingGroup:
    """One question with one right passage and its negatives."""

    source: str  # "l1" | "l3" | "l4"
    query: str
    positive: Passage
    negatives: tuple[Passage, ...]


def passage_text(chunk_text: str, time_tag: str | None, variant: str) -> str:
    """What M2 reads next to the question. `m2_text` and `m2_time` differ here and nowhere else."""
    if variant not in M2_VARIANTS:
        raise ValueError(f"unknown M2 variant {variant!r}; expected one of {M2_VARIANTS}")
    return f"{time_tag} {chunk_text}" if variant == "m2_time" and time_tag else chunk_text


def question_window(
    pos_date: datetime,
    rng: random.Random,
    *,
    now: datetime,
    current_share: float,
    before: datetime | None = None,
) -> tuple[datetime, datetime]:
    """A reference window like the ones the planner makes, for which the positive is the right answer.

    With probability `current_share` the question has no date and gets [now, now]. Otherwise it asks
    about a day, or a calendar month, that ends 0-365 days after the positive (short delays are more
    likely) and before `before`, the date of the next version.

    The L4 window [question date, +7 days] is not used here: the reply is nearly always the only message
    in it, so "inside ref" gives the answer away (97% of val questions), while for a served question
    without a date the right message is always before the reference.
    """
    if before is None and rng.random() < current_share:
        return now, now
    latest = min(now, before - timedelta(seconds=1)) if before else now
    end = min(pos_date + timedelta(days=366 ** rng.random() - 1), latest)
    end = max(end, pos_date)
    day = end.replace(hour=0, minute=0, second=0, microsecond=0)
    windows = [(day, day + timedelta(days=1, seconds=-1))]
    month = day.replace(day=1)
    windows.append((month, (month + timedelta(days=32)).replace(day=1) - timedelta(seconds=1)))
    start, stop = rng.choice(windows)
    return (start, stop) if stop <= latest else (end, end)


def m2_groups(
    l1: Sequence[dict],
    l3: Sequence[dict],
    l4: Sequence[dict],
    chunks: ChunkTexts,
    doc_dates: Mapping[str, datetime],
    mined: Mapping[str, Sequence[str]],
    *,
    now: datetime,
    current_share: float = 0.8,
    negatives: int = 7,
    seed: int = 42,
) -> list[RankingGroup]:
    """The examples of both variants: the same questions, positives and negatives, in the same order.

    L1 negatives are the zero-shot hybrid's (`mined`: question doc_id -> doc_ids, best first), so M2 does
    not wait for M1; they are about something else, whatever their date. L4 adds same-group messages that
    only time can tell apart: older ones, and ones written after the reference (not decided yet).
    Windows come from `question_window`, so training and serving see the same kind of time words.
    """
    rng = random.Random(seed)
    groups: list[RankingGroup] = []
    seen: set[tuple[str, str]] = set()
    for r in l1:
        pool = list(mined.get(r["query_doc_id"], ()))
        key = (r["query_doc_id"], r["pos_doc_id"])
        if not pool or key in seen:
            continue
        seen.add(key)
        window = question_window(doc_dates[r["pos_doc_id"]], rng, now=now, current_share=current_share)
        docs = [r["pos_doc_id"], *rng.sample(pool, min(negatives, len(pool)))]
        pos, *negs = (
            Passage(chunks.best(d, r["query"]), format_time_tag(*window, doc_dates[d])) for d in docs
        )
        groups.append(RankingGroup("l1", r["query"], pos, tuple(negs)))

    for r in l4:
        kept = r["negatives"][:negatives]
        pos_date = datetime.fromisoformat(r["pos_date"])
        later = [datetime.fromisoformat(n["date"]) for n in kept if n["kind"] == "future"]
        later = [d for d in later if d > pos_date]
        window = question_window(
            pos_date, rng, now=now, current_share=0.0, before=min(later) if later else None
        )
        pos, *negs = (
            Passage(chunks.best(d, r["query"]), format_time_tag(*window, datetime.fromisoformat(date)))
            for d, date in [(r["pos_doc_id"], r["pos_date"])] + [(n["doc_id"], n["date"]) for n in kept]
        )
        groups.append(RankingGroup("l4", r["query"], pos, tuple(negs)))

    for r in l3:
        texts = list(r["neg_texts"])
        if not texts:
            continue
        picked = rng.sample(texts, min(negatives, len(texts)))
        groups.append(
            RankingGroup("l3", r["query"], Passage(r["pos_text"]), tuple(Passage(t) for t in picked))
        )
    rng.shuffle(groups)
    return groups


def tag_only_top1(train: Iterable[RankingGroup], val: Iterable[RankingGroup]) -> dict[str, float]:
    """How often the time words *alone* pick the positive: a check that the data needs the text.

    Each relation and distance ("before ref, >1 year") is scored with its share of positives in `train`;
    ties count as a random pick. `chance` is a random pick among all passages. A value near 100 means the
    window gives the answer away, and m2_time would learn that instead of relevance.
    """

    def words(tag: str) -> str:
        return tag.rsplit("[doc: ", 1)[1].split(", ", 1)[1]

    pos: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for g in train:
        if g.positive.time_tag:
            pos[words(g.positive.time_tag)] += 1
            total.update(words(p.time_tag) for p in (g.positive, *g.negatives) if p.time_tag)
    hits: dict[str, list[float]] = {}
    for g in val:
        if not g.positive.time_tag or not g.negatives:
            continue
        own, *others = (
            pos[words(p.time_tag)] / max(total[words(p.time_tag)], 1)
            for p in (g.positive, *g.negatives)
            if p.time_tag
        )
        best = max(others)
        hits.setdefault(g.source, []).append(0.0 if own < best else 1.0 / (1 + sum(o == own for o in others)))
        hits.setdefault(f"{g.source}_chance", []).append(1.0 / (1 + len(others)))
    return {name: round(100 * sum(v) / len(v), 2) for name, v in sorted(hits.items())}


def m2_rows(groups: Iterable[RankingGroup], variant: str) -> list[dict[str, Any]]:
    """Flat (query, passage, label) rows for binary cross-entropy."""
    rows: list[dict[str, Any]] = []
    for g in groups:
        rows.append({"query": g.query, "passage": g.positive.render(variant), "label": 1.0})
        rows += [{"query": g.query, "passage": n.render(variant), "label": 0.0} for n in g.negatives]
    return rows
