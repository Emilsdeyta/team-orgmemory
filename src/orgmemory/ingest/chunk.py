"""Chunk the messages into the chunk table (issue #4, ARCHITECTURE §3.4).

    python -m orgmemory.ingest.chunk [--config configs/default.yaml]

Every chunk is ``header + "\\n" + window``: the header is ``YYYY-MM-DD | sender | subject`` (config
``chunking.header``), the window a run of body tokens. A chunk holds at most ``chunking.max_tokens``
tokens in all, header included, counted with the dense encoder's tokenizer (bge, no special tokens),
so the encoder, the M2 input (≤256 tokens) and the M3 prompt budget see exactly what was counted.

Windows overlap by ``chunking.stride`` tokens and end on a word boundary, so a word is not cut into
word pieces; a run with no word boundary (a long URL) is cut where the budget ends, and if that cut
re-tokenises into more pieces, the window is shortened until the whole chunk fits. A header longer
than ``MAX_HEADER_TOKENS`` (a very long subject) is shortened, so every chunk keeps room for its body.
A message with an empty body still gets one chunk, its header: every message has at least one chunk.

Forwarded text. Cleaning (#1) keeps quoted and forwarded text out of a message's own text. When that
text's original is not in the corpus (no reply link, #2) and it has at least
``chunking.forwarded_min_words`` words, it is indexed as at most ``chunking.max_forwarded_chunks``
extra chunks ``{doc_id}:f{i}`` whose header ends in ``| forwarded``, so an "FYI" forward still finds
the announcement it carries, and the answer can say who forwarded it.

Window text is a slice of the original body (from the tokenizer's character offsets), never
detokenised text. Chunk ids are ``{doc_id}:{i}``, stable for the same messages and settings.

Writes ``data/interim/chunks.jsonl`` (chunk_id, doc_id, text) and
``results/enron_stats/chunk_counts.json``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from orgmemory.ingest.clean import _PROSE_WORD, strip_disclaimer, strip_signature
from orgmemory.schemas import Chunk, Message
from orgmemory.utils.config import load_config

Span = tuple[int, int]
# A batch tokenizer: texts -> per text, the (start, end) character offsets of its tokens.
Tokenize = Callable[[Sequence[str]], list[list[Span]]]

DEFAULT_TOKENIZER = "BAAI/bge-base-en-v1.5"
WHITESPACE = "whitespace"
MAX_HEADER_TOKENS = 64
MAX_FORWARDED_CHUNKS = 4
_QUOTE_MARK = re.compile(r"^[ \t]*(?:>[ \t]?)+", re.M)
_NOTICE = re.compile(
    r"confidential|privileged|intended (?:solely |only |exclusively )?for|intended recipient|"
    r"(?:receive[sd]?|sent) (?:this|the) (?:e-?mail |message |communication |transmission )?in error|"
    r"named (?:person|addressee)|attorney.client",
    re.I,
)
MAX_NOTICE_WORDS = 150
INDEXED_SIM = 0.9  # forwarded text this close to a corpus message is that message (DATA.md "Chunks")
MAX_MATCH_CHARS = 3000
_ADDRESS = re.compile(r"@|/[A-Z]{2,}/")
_KEEP_HEADER = re.compile(r"^\s*(?:from|subject)\s*:", re.I)
# Forward/reply header lines that say nothing about the content: recipients, send time, separators,
# raw MIME headers, a time on its own line ("06/27/2000 09:11 PM", "PM -------").
_HEADER_NOISE = re.compile(
    r"^\s*(?:(?:to|cc|bcc|sent|date|importance|received|mime-version|message-id|return-path|"
    r"content-[\w-]+|x-[\w-]+)\s*:"
    r"|-{2,}\s*(?:original message|forwarded by)"
    r"|\d{1,2}[/:]\d{1,2}[\d/:\s]*(?:am|pm)?\s*-*\s*$"
    r"|(?:am|pm)\s*-{3,}\s*$)",
    re.I,
)
_MAILTO = re.compile(r"\s*\[mailto:[^\]]*\]", re.I)
BATCH = 2048


def whitespace_tokenize(texts: Sequence[str]) -> list[list[Span]]:
    """Whitespace-separated words as tokens: the no-model tokenizer for tests and quick runs."""
    return [[m.span() for m in re.finditer(r"\S+", t)] for t in texts]


def hf_tokenize(name: str) -> Tokenize:
    """The fast tokenizer of a Hugging Face model, without special tokens, truncation or padding."""
    try:
        from tokenizers import Tokenizer
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "chunking with a model tokenizer needs `tokenizers` (pip install tokenizers)"
        ) from e
    tok = Tokenizer.from_pretrained(name)
    tok.no_truncation()
    tok.no_padding()

    def run(texts: Sequence[str]) -> list[list[Span]]:
        return [list(e.offsets) for e in tok.encode_batch(list(texts), add_special_tokens=False)]

    return run


def make_tokenizer(name: str) -> Tokenize:
    return whitespace_tokenize if name == WHITESPACE else hf_tokenize(name)


def _word_start(spans: Sequence[Span], i: int, lo: int) -> int:
    """Move token index i back until token i starts a word (whitespace before it), not below lo."""
    while i > lo and spans[i][0] == spans[i - 1][1]:
        i -= 1
    return i


def windows(spans: Sequence[Span], budget: int, stride: int) -> list[tuple[int, int]]:
    """Token ranges [start, end) of at most `budget` tokens, overlapping by about `stride` tokens.

    Ends are moved back to a word boundary unless that would halve the window; starts are moved back
    to the start of their word unless that would double the overlap.
    """
    n = len(spans)
    if n == 0:
        return [(0, 0)]
    budget = max(1, budget)
    stride = min(max(0, stride), budget - 1)
    out = []
    start = 0
    while True:
        end = min(n, start + budget)
        if end < n:
            snapped = _word_start(spans, end, start + 1)
            if snapped - start >= budget // 2:
                end = snapped
        out.append((start, end))
        if end >= n:
            return out
        nxt = max(end - stride, start + 1)
        snapped = _word_start(spans, nxt, start + 1)
        start = snapped if end - snapped <= 2 * stride else nxt


def chunk_messages(
    messages: Iterable[Message],
    tokenize: Tokenize,
    max_tokens: int = 256,
    stride: int = 32,
    header: str = "{date:%Y-%m-%d} | {sender} | {subject}",
    forwarded: Mapping[str, str] | None = None,
    max_forwarded_chunks: int = MAX_FORWARDED_CHUNKS,
) -> list[Chunk]:
    """Chunks of every message, in message order, each at most `max_tokens` tokens.

    `forwarded` maps a doc_id to quoted / forwarded text whose original is not in the corpus; it
    becomes at most `max_forwarded_chunks` extra chunks `{doc_id}:f{i}` with the header marked
    `| forwarded`, after the message's own chunks.
    """
    forwarded = forwarded or {}
    items: list[_Item] = []
    for m in messages:
        head = header.format(date=m.date, sender=m.sender, subject=m.subject)
        items.append(_Item(m.doc_id, "", head, m.body, None))
        if m.doc_id in forwarded:
            items.append(
                _Item(m.doc_id, "f", f"{head} | forwarded", forwarded[m.doc_id], max_forwarded_chunks)
            )
    out: list[Chunk] = []
    for lo in range(0, len(items), BATCH):
        out += _chunk_batch(items[lo : lo + BATCH], tokenize, max_tokens, stride)
    return out


@dataclass(frozen=True)
class _Item:
    doc_id: str
    prefix: str  # "" for the message's own text, "f" for forwarded text
    header: str
    text: str
    max_windows: int | None


def _chunk_batch(items: Sequence[_Item], tokenize: Tokenize, max_tokens: int, stride: int) -> list[Chunk]:
    head_spans = tokenize([it.header for it in items])
    text_spans = tokenize([it.text for it in items])
    parts = []  # (item, header, text spans, window start, window end)
    for it, hs, ts in zip(items, head_spans, text_spans, strict=True):
        h = it.header
        if len(hs) > MAX_HEADER_TOKENS:
            h, hs = h[: hs[MAX_HEADER_TOKENS - 1][1]], hs[:MAX_HEADER_TOKENS]
        if it.prefix and not ts:
            continue  # forwarded text with no tokens adds nothing
        parts += [(it, h, ts, s, e) for s, e in windows(ts, max_tokens - len(hs), stride)[: it.max_windows]]
    texts = [_text(*p) for p in parts]
    # A window cut inside a word can re-tokenise into more pieces; shorten those until they fit.
    over = [i for i, n in enumerate(map(len, tokenize(texts))) if n > max_tokens]
    while over:
        for i in over:
            it, h, ts, s, e = parts[i]
            parts[i] = (it, h, ts, s, max(s + 1, e - 1))
            texts[i] = _text(*parts[i])
        over = [
            i
            for i, n in zip(over, map(len, tokenize([texts[i] for i in over])), strict=True)
            if n > max_tokens
        ]
    out, counter = [], {}
    for (it, *_), text in zip(parts, texts, strict=True):
        key = (it.doc_id, it.prefix)
        i = counter[key] = counter.get(key, -1) + 1
        out.append(Chunk(f"{it.doc_id}:{it.prefix}{i}", it.doc_id, text))
    return out


def _text(it: _Item, header: str, spans: Sequence[Span], s: int, e: int) -> str:
    body = it.text[spans[s][0] : spans[e - 1][1]] if e > s else ""
    return f"{header}\n{body}" if body else header


def drop_boilerplate(text: str) -> str:
    """Text without short confidentiality-notice paragraphs, header noise and address-only lines.

    Enron's own disclaimer is removed in cleaning (#1); notices of law firms and counterparties are
    not, and the same notice under many different forwards would make them look like copies.
    Header lines keep their From / Subject (who wrote the original, about what); other lines made of
    addresses ("Mark Taylor/HOU/ECT@ECT, ...") with almost no words, To / Cc / Sent lines, separators
    and send times are dropped: they cost tokens in every chunk and carry no content.
    """
    lines = [
        _MAILTO.sub("", x)
        for x in text.splitlines()
        if _KEEP_HEADER.match(x)
        or not (_HEADER_NOISE.match(x) or (_ADDRESS.search(x) and len(_PROSE_WORD.findall(x)) < 3))
    ]
    paragraphs = re.split(r"\n\s*\n", "\n".join(lines))
    kept = [x for x in paragraphs if not (_NOTICE.search(x) and len(x.split()) <= MAX_NOTICE_WORDS)]
    return "\n\n".join(x.strip() for x in kept if x.strip())


def forwarded_texts(clean_df: pd.DataFrame, threads_df: pd.DataFrame, min_words: int = 50) -> dict[str, str]:
    """Quoted / forwarded text of messages whose original is not in the corpus, by doc_id.

    `removed` (#1) is the quoted part, then the message's own disclaimer and signature; the same
    cleaning functions take those two off its end again, and quote marks are dropped. A message
    linked to a parent (#2) is left out: its quoted text is that parent's text, already indexed.
    Other firms' confidentiality notices and address-only header lines are dropped (`drop_boilerplate`).
    With `body` in `clean_df`, text that a corpus message already holds is left out too
    (`already_indexed`): the original was there, only the reply link was not found.
    """
    linked = set(threads_df.doc_id[threads_df.parent_id.notna()])
    out = {}
    for doc_id, removed in zip(clean_df.doc_id, clean_df.removed.fillna(""), strict=True):
        if doc_id in linked or len(removed.split()) < min_words:
            continue
        text, _ = strip_signature(strip_disclaimer(removed)[0].rstrip())
        text = drop_boilerplate(_QUOTE_MARK.sub("", text))
        if len(text.split()) >= min_words:
            out[doc_id] = text
    if "body" in clean_df:
        for d in already_indexed(out, clean_df.body.fillna("")):
            del out[d]
    return out


def already_indexed(texts: Mapping[str, str], bodies: pd.Series, sim: float = INDEXED_SIM,
                    min_words: int = 30, batch: int = 2000) -> set[str]:  # fmt: skip
    """Keys of `texts` that some body of >= `min_words` words matches with TF-IDF cosine >= `sim`."""
    if not texts:
        return set()
    from sklearn.feature_extraction.text import TfidfVectorizer

    bodies = bodies[bodies.str.split().str.len() >= min_words]
    if bodies.empty:
        return set()
    big = len(bodies) >= 100  # rare and very common words are dropped only in a real corpus
    vec = TfidfVectorizer(
        min_df=2 if big else 1, max_df=0.5 if big else 1.0, sublinear_tf=True, dtype=np.float32
    )
    corpus = vec.fit_transform(bodies).T.tocsr()
    keys = list(texts)
    out = set()
    for lo in range(0, len(keys), batch):
        part = keys[lo : lo + batch]
        best = (vec.transform([texts[k][:MAX_MATCH_CHARS] for k in part]) @ corpus).max(axis=1)
        out |= {k for k, v in zip(part, best.toarray().ravel(), strict=True) if v >= sim}
    return out


def token_counts(chunks: Sequence[Chunk], tokenize: Tokenize) -> np.ndarray:
    """Tokens per chunk text, re-counted from scratch (the check that the budget holds)."""
    counts = []
    for lo in range(0, len(chunks), BATCH):
        counts += [len(s) for s in tokenize([c.text for c in chunks[lo : lo + BATCH]])]
    return np.asarray(counts, dtype=np.int64)


def write_chunks(chunks: Iterable[Chunk], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(
                json.dumps({"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text}, ensure_ascii=False)
            )
            f.write("\n")


def counts(chunks: Sequence[Chunk], n_messages: int, tokens: np.ndarray, max_tokens: int, name: str) -> dict:
    """Counts for DATA.md; message-level counts use each message's own chunks only."""
    own = [c for c in chunks if ":f" not in c.chunk_id]
    fwd_docs = {c.doc_id for c in chunks if ":f" in c.chunk_id}
    per_doc = np.bincount(np.unique([c.doc_id for c in own], return_inverse=True)[1])
    pct = [50, 90, 99]
    return {
        "tokenizer": name,
        "max_tokens": max_tokens,
        "messages": n_messages,
        "chunks": len(chunks),
        "own_chunks": len(own),
        "forwarded_chunks": len(chunks) - len(own),
        "messages_with_forwarded_chunks": len(fwd_docs),
        "messages_with_several_own_chunks": int((per_doc > 1).sum()),
        "own_chunks_per_message": {"max": int(per_doc.max())}
        | {f"p{q}": float(np.percentile(per_doc, q)) for q in pct},
        "tokens_per_chunk": {"max": int(tokens.max())}
        | {f"p{q}": float(np.percentile(tokens, q)) for q in pct},
        "chunks_over_max_tokens": int((tokens > max_tokens).sum()),
    }


def main(argv: list[str] | None = None) -> int:
    from orgmemory.store import Store

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--messages", default=None, help="default: corpus.messages")
    ap.add_argument("--out", default=None, help="default: corpus.chunks")
    ap.add_argument(
        "--clean", default="data/interim/clean.parquet", help="removed text, for forwarded chunks"
    )
    ap.add_argument("--threads", default="data/interim/threads.parquet", help="parent links (#2)")
    ap.add_argument(
        "--no-forwarded", action="store_true", help="own text only, overriding chunking.forwarded"
    )
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help=f"HF model name or {WHITESPACE!r}")
    ap.add_argument("--counts", default="results/enron_stats/chunk_counts.json")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ch = cfg["chunking"]
    messages = Store.from_jsonl(args.messages or cfg["corpus"]["messages"]).messages
    tokenize = make_tokenizer(args.tokenizer)
    fwd = {}
    if ch.get("forwarded", False) and not args.no_forwarded:
        clean_df = pd.read_parquet(args.clean, columns=["doc_id", "body", "removed"])
        threads_df = pd.read_parquet(args.threads, columns=["doc_id", "parent_id"])
        fwd = forwarded_texts(
            clean_df[clean_df.doc_id.isin(messages.keys())], threads_df, ch["forwarded_min_words"]
        )
    chunks = chunk_messages(
        messages.values(),
        tokenize,
        ch["max_tokens"],
        ch["stride"],
        ch["header"],
        fwd,
        ch.get("max_forwarded_chunks", MAX_FORWARDED_CHUNKS),
    )
    write_chunks(chunks, args.out or cfg["corpus"]["chunks"])
    out = counts(chunks, len(messages), token_counts(chunks, tokenize), ch["max_tokens"], args.tokenizer)
    Path(args.counts).parent.mkdir(parents=True, exist_ok=True)
    Path(args.counts).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
