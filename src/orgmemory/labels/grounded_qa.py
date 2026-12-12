"""L5 grounded QA for M3 from QMSum (issue #12, ARCHITECTURE §3.5).

    python -m orgmemory.labels.grounded_qa

Each example is the prompt the product sends (`summarize/prompt.py`): a QMSum query, four numbered
sources, and as target the gold answer with a citation ``[n]`` after every sentence, or
``NOT_FOUND``. Official train and val splits only; QMSum test stays for evaluation.

Sources are chunks of the meeting transcript built like the e-mail chunks (#4): at most 256 tokens
with the header, bge tokenizer, windows on word boundaries. The header is
``meeting | speaker | topic`` in the place of ``date | sender | subject``.

Rules that keep the target supported by the sources:
  * Gold chunks are those that overlap the query's relevant span. At most 3 are kept: the ones that
    cover most of the answer's content words, and only if they cover at least 90% of what the whole
    span covers and at least 20% of the answer (QMSum answers paraphrase; below that the span does
    not support the answer). A query whose evidence does not fit is dropped (counted), not cut.
  * The other sources are chunks of the same meeting outside the span, the ones closest to the
    query, unless one covers the answer as well as a gold chunk does.
  * Every answer sentence cites the kept gold chunk that shares most of its words.
  * 15% of examples are ``NOT_FOUND``: a query with the four closest chunks of a meeting from another
    domain (product design, academic, parliamentary committee), so the sources look related but
    cannot hold the answer. Another meeting of the same domain might (many AMI meetings design the
    same remote control).
  * Source order is shuffled per example (seeded), so the gold is not always [1].

Writes ``data/labels/l5_{train,val}.jsonl`` and ``results/meetings/l5_counts.json``.
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from orgmemory.ingest.chunk import DEFAULT_TOKENIZER, Tokenize, make_tokenizer, windows
from orgmemory.labels.qmsum import load_qmsum_file
from orgmemory.summarize.prompt import NOT_FOUND, SYSTEM_QA, chat, qa_user

N_SOURCES = 4
MAX_GOLD = 3
MIN_COVER_SHARE = 0.9
MIN_ANSWER_COVER = 0.2
NOT_FOUND_SHARE = 0.15
_WORD = re.compile(r"[a-z][a-z'-]{2,}")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_MARK = re.compile(r"\{[a-z]+\}|(?:@ ?)+@", re.I)
_SPACED_PUNCT = re.compile(r" ([.,?!;:])")
_SPACED_CLITIC = re.compile(r" ('(?:s|re|ll|t|ve|m|d)\b)")
_AMI_ROLES = {"project manager", "marketing", "user interface", "industrial designer"}
_ICSI_ROLE = re.compile(r"^(?:phd|professor|grad|postdoc|undergrad)\b", re.I)


@dataclass(frozen=True)
class Source:
    header: str
    text: str
    turns: frozenset[int]


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in ENGLISH_STOP_WORDS}


def cover(answer: set[str], text_words: set[str]) -> float:
    return len(answer & text_words) / len(answer) if answer else 0.0


def domain(meeting: dict[str, Any]) -> str:
    """product (AMI), academic (ICSI) or committee, from the speaker labels."""
    speakers = {str(t.get("speaker") or "").strip().lower() for t in meeting.get("meeting_transcripts") or []}
    if speakers and speakers <= _AMI_ROLES:
        return "product"
    if any(_ICSI_ROLE.match(s) for s in speakers):
        return "academic"
    return "committee"


def clean_turn(text: str) -> str:
    """A transcript turn without annotation marks ({disfmarker}, {vocalsound}, @ @) or spaced clitics."""
    text = _MARK.sub(" ", text)
    text = _SPACED_PUNCT.sub(r"\1", " ".join(text.split()))
    return _SPACED_CLITIC.sub(r"\1", text).strip()


def meeting_sources(
    mid: str, meeting: dict[str, Any], tokenize: Tokenize, max_tokens: int = 256, stride: int = 32
) -> list[Source]:
    """Chunks of one transcript: one line per turn, windows of the e-mail chunker.

    The text budget is ``max_tokens`` minus the longest header this meeting can produce, and a chunk
    whose cut re-tokenizes longer is shrunk, so header + text never exceed ``max_tokens``.
    """
    turns = [
        (" ".join(str(t.get("speaker") or "Speaker").split()), clean_turn(str(t.get("content") or "")))
        for t in meeting.get("meeting_transcripts") or []
    ]
    lines, starts, ids, pos = [], [], [], 0  # turns left empty by the cleanup get no line
    for i, (speaker, content) in enumerate(turns):
        if not content:
            continue
        line = f"{speaker}: {content}"
        starts.append(pos)
        ids.append(i)
        lines.append(line)
        pos += len(line) + 1
    text = "\n".join(lines)
    topics = []
    for t in meeting.get("topic_list") or []:
        for span in t.get("relevant_text_span") or ():
            if len(span) == 2:
                topics.append((int(span[0]), int(span[1]), " ".join(str(t.get("topic") or "").split())))

    def header(first: int) -> str:
        topic = next((name for a, b, name in topics if a <= first <= b), "")
        return f"meeting {mid} | {turns[first][0]} | {topic}".rstrip(" |")

    def length(h: str, body: str) -> int:
        return len(tokenize([f"{h}\n{body}"])[0])

    headers = {
        f"meeting {mid} | {sp} | {tp}".rstrip(" |")
        for sp, c in turns
        if c
        for tp in {""} | {t[2] for t in topics}
    }
    budget = max_tokens - max((len(x) for x in tokenize(sorted(headers))), default=0)
    spans = tokenize([text])[0]
    out = []
    for s, e in windows(spans, budget, stride):
        if e <= s or not spans:
            continue
        lo = spans[s][0]
        first = ids[bisect.bisect_right(starts, lo) - 1]
        h = header(first)
        while e - 1 > s and length(h, text[lo : spans[e - 1][1]]) > max_tokens:
            e -= 1
        hi = spans[e - 1][1]
        cut = text.rfind("\n", lo, hi)
        if cut > lo and text[cut + 1 : hi].rstrip().endswith(":") and ": " not in text[cut + 1 : hi]:
            hi = cut  # the window ended on a speaker label with no words of the turn
        last = ids[bisect.bisect_right(starts, hi - 1) - 1]
        out.append(Source(h, text[lo:hi], frozenset(range(first, last + 1))))
    return out


def _pick_gold(answer: set[str], gold: list[Source]) -> list[Source] | None:
    full = cover(answer, set().union(*(content_words(g.text) for g in gold)))
    if full == 0:
        return None
    words = [content_words(g.text) for g in gold]
    chosen: list[int] = []
    seen: set[str] = set()
    while len(chosen) < min(MAX_GOLD, len(gold)):
        best = max(
            (i for i in range(len(gold)) if i not in chosen), key=lambda i: len((words[i] - seen) & answer)
        )
        if not (words[best] - seen) & answer and chosen:
            break
        chosen.append(best)
        seen |= words[best]
    if cover(answer, seen) < max(MIN_COVER_SHARE * full, MIN_ANSWER_COVER):
        return None
    return [gold[i] for i in sorted(chosen)]


def _closest(query: set[str], pool: Sequence[Source], k: int) -> list[Source]:
    return sorted(pool, key=lambda c: (-len(query & content_words(c.text)), c.header, c.text))[:k]


def cite(answer: str, sources: Sequence[Source], gold_positions: Sequence[int]) -> str:
    """Each sentence of the answer followed by [n] of the gold source sharing most of its words."""
    out = []
    for sentence in _SENTENCE.split(answer.strip()):
        words = content_words(sentence)
        n = max(gold_positions, key=lambda i: (len(words & content_words(sources[i].text)), -i))
        out.append(f"{sentence.rstrip()} [{n + 1}]")
    return " ".join(out)


def build_split(
    meetings: Sequence[dict[str, Any]], split: str, tokenize: Tokenize, seed: int = 42
) -> tuple[list[dict], Counter]:
    if split not in ("train", "val"):
        raise ValueError(f"L5 uses QMSum's official train and val splits only, got {split!r}")
    rng = random.Random(f"{seed}-{split}")
    counts: Counter = Counter()
    chunked = [(f"{split}{i:03d}", m, domain(m)) for i, m in enumerate(meetings)]
    sources = {mid: meeting_sources(mid, m, tokenize) for mid, m, _ in chunked}
    out: list[dict] = []
    for mid, m, _dom in chunked:
        for q in m.get("specific_query_list") or []:
            counts["queries"] += 1
            question, answer = " ".join(q["query"].split()), " ".join(q["answer"].split())
            gold_turns = {i for a, b in q.get("relevant_text_span") or () for i in range(int(a), int(b) + 1)}
            gold = [c for c in sources[mid] if c.turns & gold_turns]
            kept = _pick_gold(content_words(answer), gold) if gold else None
            if not kept:
                counts["dropped_evidence_does_not_fit"] += 1
                continue
            bar = min(cover(content_words(answer), content_words(g.text)) for g in kept)
            pool = [
                c
                for c in sources[mid]
                if not c.turns & gold_turns and cover(content_words(answer), content_words(c.text)) < bar
            ]
            others = _closest(content_words(question), pool, N_SOURCES - len(kept))
            if len(kept) + len(others) < N_SOURCES:
                counts["dropped_too_few_sources"] += 1
                continue
            order = kept + others
            rng.shuffle(order)
            gold_pos = [i for i, c in enumerate(order) if c in kept]
            out.append(
                _example(
                    f"L5-{split}-{len(out) + 1:05d}",
                    split,
                    mid,
                    question,
                    order,
                    cite(answer, order, gold_pos),
                    gold_pos,
                )
            )
            counts["answered"] += 1
    n_nf = round(counts["answered"] * NOT_FOUND_SHARE / (1 - NOT_FOUND_SHARE))
    answered = list(out)
    for x in rng.sample(answered, min(n_nf, len(answered))):
        dom = next(d for mid, _, d in chunked if mid == x["meeting"])
        pool = [c for mid, _, d in chunked if d != dom for c in sources[mid]]
        if len(pool) < N_SOURCES:
            continue
        order = _closest(content_words(x["question"]), pool, N_SOURCES)
        rng.shuffle(order)
        out.append(
            _example(
                f"L5-{split}-{len(out) + 1:05d}", split, x["meeting"], x["question"], order, NOT_FOUND, []
            )
        )
        counts["not_found"] += 1
    return out, counts


def _example(
    eid: str,
    split: str,
    mid: str,
    question: str,
    order: Sequence[Source],
    target: str,
    gold_pos: Sequence[int],
) -> dict:
    pairs = [(c.header, c.text) for c in order]
    return {
        "id": eid,
        "split": split,
        "source": "qmsum",
        "meeting": mid,
        "question": question,
        "sources": [{"header": h, "text": t} for h, t in pairs],
        "gold_sources": [i + 1 for i in gold_pos],
        "target": target,
        "messages": chat(SYSTEM_QA, qa_user(question, pairs), target),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qmsum-dir", default="data/raw/qmsum")
    ap.add_argument("--out-dir", default="data/labels")
    ap.add_argument("--counts", default="results/meetings/l5_counts.json")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    tokenize = make_tokenizer(args.tokenizer)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "val"):
        rows, counts = build_split(
            load_qmsum_file(Path(args.qmsum_dir) / f"{split}.jsonl"), split, tokenize, args.seed
        )
        with open(out_dir / f"l5_{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[split] = dict(counts) | {"examples": len(rows)}
    Path(args.counts).parent.mkdir(parents=True, exist_ok=True)
    Path(args.counts).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
