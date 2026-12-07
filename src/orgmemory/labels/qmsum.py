"""L3 QMSum query->span-chunk pairs from official train/val splits (issue #11, ARCHITECTURE §3.5).

Rules:
  * Uses QMSum's official ``train`` and ``val`` splits only (never ``test``).
  * Chunks meeting transcripts into <= ``max_tokens`` windows (default 256, stride 32).
  * Positive = chunk overlapping a ``relevant_text_span``.
  * Negatives = other chunks of the same meeting that do not overlap any relevant span.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_CHUNK_TOKENS = 256
CHUNK_STRIDE = 32


@dataclass(frozen=True)
class L3Pair:
    label_id: str
    split: str
    meeting_id: str
    query: str
    pos_chunk_id: str
    pos_text: str
    neg_chunk_ids: tuple[str, ...]
    neg_texts: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "split": self.split,
            "meeting_id": self.meeting_id,
            "query": self.query,
            "pos_chunk_id": self.pos_chunk_id,
            "pos_text": self.pos_text,
            "neg_chunk_ids": list(self.neg_chunk_ids),
            "neg_texts": list(self.neg_texts),
        }


def chunk_transcript(
    meeting_id: str,
    turns: Sequence[dict[str, Any]],
    *,
    max_tokens: int = MAX_CHUNK_TOKENS,
    stride: int = CHUNK_STRIDE,
) -> list[tuple[str, str, set[int]]]:
    """Chunk turns into (chunk_id, text, turn_indices) windows of at most ``max_tokens`` words."""
    turn_words: list[tuple[int, list[str]]] = []
    for idx, t in enumerate(turns):
        speaker = str(t.get("speaker") or "Speaker").strip()
        content = str(t.get("content") or "").strip()
        if not content:
            continue
        words = f"{speaker}: {content}".split()
        turn_words.append((idx, words))

    flat_words: list[str] = []
    word_turn: list[int] = []
    for idx, words in turn_words:
        flat_words.extend(words)
        word_turn.extend([idx] * len(words))

    if not flat_words:
        return []

    step = max(1, max_tokens - stride)
    chunks: list[tuple[str, str, set[int]]] = []
    start = 0
    c_idx = 0
    while start < len(flat_words):
        end = min(len(flat_words), start + max_tokens)
        text = " ".join(flat_words[start:end])
        covered = set(word_turn[start:end])
        chunks.append((f"qmsum:{meeting_id}:{c_idx}", text, covered))
        if end == len(flat_words):
            break
        start += step
        c_idx += 1
    return chunks


def extract_qmsum_pairs(
    meetings: Iterable[dict[str, Any]],
    *,
    split: str,
    max_tokens: int = MAX_CHUNK_TOKENS,
    stride: int = CHUNK_STRIDE,
) -> list[L3Pair]:
    """Extract L3 pairs from QMSum meeting JSON objects for ``split`` (``train`` or ``val``)."""
    if split not in ("train", "val"):
        raise ValueError(f"L3 only uses official 'train' or 'val' splits, got {split!r}")

    out: list[L3Pair] = []
    for m_idx, meeting in enumerate(meetings):
        mid = str(meeting.get("meeting_id") or meeting.get("id") or f"{split}_{m_idx:04d}")
        turns = meeting.get("meeting_transcripts") or []
        chunks = chunk_transcript(mid, turns, max_tokens=max_tokens, stride=stride)
        if len(chunks) < 2:
            continue

        queries = list(meeting.get("specific_query_list") or []) + list(
            meeting.get("general_query_list") or []
        )
        for q_obj in queries:
            query = " ".join(str(q_obj.get("query") or "").split()).strip()
            if not query:
                continue
            gold_turns: set[int] = set()
            for span in q_obj.get("relevant_text_span") or ():
                if len(span) != 2:
                    continue
                lo, hi = int(span[0]), int(span[1])
                gold_turns.update(range(min(lo, hi), max(lo, hi) + 1))
            if not gold_turns:
                continue

            pos_chunks = [(cid, txt) for cid, txt, cov in chunks if cov & gold_turns]
            neg_chunks = [(cid, txt) for cid, txt, cov in chunks if not (cov & gold_turns)]
            if not pos_chunks or not neg_chunks:
                continue

            neg_ids = tuple(cid for cid, _ in neg_chunks)
            neg_txts = tuple(txt for _, txt in neg_chunks)
            for pos_cid, pos_txt in pos_chunks:
                out.append(
                    L3Pair(
                        label_id=f"L3-{split}-{len(out) + 1:06d}",
                        split=split,
                        meeting_id=mid,
                        query=query,
                        pos_chunk_id=pos_cid,
                        pos_text=pos_txt,
                        neg_chunk_ids=neg_ids,
                        neg_texts=neg_txts,
                    )
                )
    return out


def load_qmsum_file(path: str | Path) -> list[dict[str, Any]]:
    """Read a QMSum JSONL or JSON array file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]
