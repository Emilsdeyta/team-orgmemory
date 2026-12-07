"""L4 temporal triples and M2 word-level time tags (issue #11, ARCHITECTURE §3.5 & §5).

Rules:
  * Query = L1 query with window = [question_date, question_date + 7 days].
  * Positive = the L1 reply dated inside [window_start, window_end].
  * Negatives = same-group messages before window_start (``stale``) and after window_end
    (``future``), topped up to ``max_negatives`` (default 7) with other-group BM25 negatives.
  * Time tags use words, never raw delta numbers (ARCHITECTURE §5):
      ``[ref: ...] [doc: 15 Jun 2000, after ref, 1–4 weeks]``
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from orgmemory.labels.qa_pairs import L1Pair

WINDOW_DAYS = 7
DEFAULT_M2_NEGATIVES = 7


def _utc(value: Any) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _fmt_ref(start: datetime, end: datetime) -> str:
    if start.year == end.year and start.month == end.month and start.day == end.day:
        return start.strftime("%d %b %Y")
    if start.year == end.year and start.month == end.month:
        return f"{start.day:02d}–{end.day:02d} {start:%b %Y}"
    if start.year == end.year:
        return f"{start:%d %b}–{end:%d %b %Y}"
    return f"{start:%d %b %Y}–{end:%d %b %Y}"


def distance_bucket(days: float) -> str:
    """Map absolute day distance to ARCHITECTURE §5 word buckets."""
    d = abs(days)
    if d < 1.0:
        return "same day"
    if d <= 7.0:
        return "≤1 week"
    if d <= 28.0:
        return "1–4 weeks"
    if d <= 90.0:
        return "1–3 months"
    if d <= 365.0:
        return "3–12 months"
    return ">1 year"


def format_time_tag(window_start: datetime, window_end: datetime, doc_date: datetime) -> str:
    """Format reference window and document timestamp as words for ``m2_time``."""
    ws, we, dd = _utc(window_start), _utc(window_end), _utc(doc_date)
    if dd < ws:
        relation = "before ref"
        delta_days = (ws - dd).total_seconds() / 86400.0
    elif dd > we:
        relation = "after ref"
        delta_days = (dd - we).total_seconds() / 86400.0
    else:
        relation = "inside ref"
        delta_days = (dd - ws).total_seconds() / 86400.0
    bucket = distance_bucket(delta_days)
    return f"[ref: {_fmt_ref(ws, we)}] [doc: {dd:%d %b %Y}, {relation}, {bucket}]"


@dataclass(frozen=True)
class TemporalNegative:
    doc_id: str
    date: str
    kind: str  # "stale" | "future" | "other_group"
    time_tag: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "date": self.date,
            "kind": self.kind,
            "time_tag": self.time_tag,
            "text": self.text,
        }


@dataclass(frozen=True)
class L4Triple:
    label_id: str
    split: str
    query: str
    window_start: str
    window_end: str
    group_id: str
    pos_doc_id: str
    pos_date: str
    pos_time_tag: str
    pos_text: str
    negatives: tuple[TemporalNegative, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "split": self.split,
            "query": self.query,
            "window": {"start": self.window_start, "end": self.window_end},
            "group_id": self.group_id,
            "pos_doc_id": self.pos_doc_id,
            "pos_date": self.pos_date,
            "pos_time_tag": self.pos_time_tag,
            "pos_text": self.pos_text,
            "negatives": [n.to_dict() for n in self.negatives],
        }


def build_l4_triples(
    l1_pairs: Sequence[L1Pair],
    clean_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    *,
    guarded_doc_ids: Iterable[str] = (),
    window_days: int = WINDOW_DAYS,
    max_negatives: int = DEFAULT_M2_NEGATIVES,
) -> list[L4Triple]:
    """Build L4 temporal examples from L1 pairs that have same-group stale/future distractors."""
    guarded = set(guarded_doc_ids)
    msg_map = clean_df.set_index("doc_id").to_dict("index")
    thr_map = threads_df.set_index("doc_id")["group_id"].to_dict()

    # Group non-guarded corpus docs by (split, group_id) for fast stale/future lookup
    by_group: dict[tuple[str, str], list[tuple[str, datetime, str]]] = defaultdict(list)
    for did, row in msg_map.items():
        d = str(did)
        if d in guarded or d not in thr_map:
            continue
        gid = str(thr_map[d])
        sp = group_splits.get(gid)
        if sp is None:
            continue
        by_group[(sp, gid)].append((d, _utc(row["date"]), str(row.get("body") or "").strip()))
    for key in by_group:
        by_group[key].sort(key=lambda x: (x[1], x[0]))

    triples: list[L4Triple] = []
    for p in l1_pairs:
        if p.query_doc_id in guarded or p.pos_doc_id in guarded:
            continue
        w_start = _utc(p.query_date)
        w_end = w_start + timedelta(days=window_days)
        pos_dt = _utc(p.pos_date)
        if pos_dt < w_start or pos_dt > w_end:
            continue  # positive reply must lie inside the 7-day reference window

        same_group = by_group.get((p.split, p.pos_group_id), ())
        stale: list[TemporalNegative] = []
        future: list[TemporalNegative] = []
        for did, dt, body in same_group:
            if did in (p.query_doc_id, p.pos_doc_id) or not body:
                continue
            if dt < w_start:
                stale.append(
                    TemporalNegative(
                        doc_id=did,
                        date=dt.isoformat(),
                        kind="stale",
                        time_tag=format_time_tag(w_start, w_end, dt),
                        text=body,
                    )
                )
            elif dt > w_end:
                future.append(
                    TemporalNegative(
                        doc_id=did,
                        date=dt.isoformat(),
                        kind="future",
                        time_tag=format_time_tag(w_start, w_end, dt),
                        text=body,
                    )
                )

        if not stale and not future:
            continue

        # Balance stale + future first, then fill up to max_negatives with other-group negatives
        chosen: list[TemporalNegative] = []
        seen_ids = {p.query_doc_id, p.pos_doc_id}
        s_idx, f_idx = 0, 0
        while len(chosen) < max_negatives and (s_idx < len(stale) or f_idx < len(future)):
            if s_idx < len(stale):
                chosen.append(stale[s_idx])
                seen_ids.add(stale[s_idx].doc_id)
                s_idx += 1
            if len(chosen) < max_negatives and f_idx < len(future):
                chosen.append(future[f_idx])
                seen_ids.add(future[f_idx].doc_id)
                f_idx += 1

        for nid in p.neg_doc_ids:
            if len(chosen) >= max_negatives:
                break
            if nid in seen_ids or nid in guarded or nid not in msg_map or nid not in thr_map:
                continue
            if group_splits.get(str(thr_map[nid])) != p.split:
                continue
            n_row = msg_map[nid]
            n_dt = _utc(n_row["date"])
            n_body = str(n_row.get("body") or "").strip()
            if not n_body:
                continue
            chosen.append(
                TemporalNegative(
                    doc_id=nid,
                    date=n_dt.isoformat(),
                    kind="other_group",
                    time_tag=format_time_tag(w_start, w_end, n_dt),
                    text=n_body,
                )
            )
            seen_ids.add(nid)

        triples.append(
            L4Triple(
                label_id=f"L4-{len(triples) + 1:06d}",
                split=p.split,
                query=p.query,
                window_start=w_start.isoformat(),
                window_end=w_end.isoformat(),
                group_id=p.pos_group_id,
                pos_doc_id=p.pos_doc_id,
                pos_date=pos_dt.isoformat(),
                pos_time_tag=format_time_tag(w_start, w_end, pos_dt),
                pos_text=p.pos_text,
                negatives=tuple(chosen),
            )
        )
    return triples
