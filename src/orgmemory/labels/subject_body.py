"""L2 subject->body weak supervision pairs from train/val groups (issue #11, ARCHITECTURE §3.5).

Rules:
  * Query = non-generic normalised subject (reuses ``orgmemory.ingest.threads.GENERIC``).
  * Positive = cleaned message body (>= 15 tokens).
  * Capped to at most ``max_size`` (typically ``len(L1)``), sampled deterministically with ``seed``.
  * Negatives are in-batch during M1 training. Strictly excludes guarded and val/test messages.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from orgmemory.ingest.enron import normalize_subject
from orgmemory.ingest.threads import GENERIC

MIN_BODY_TOKENS = 15


@dataclass(frozen=True)
class L2Pair:
    label_id: str
    split: str
    query: str
    pos_doc_id: str
    pos_date: str
    pos_group_id: str
    pos_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "split": self.split,
            "query": self.query,
            "pos_doc_id": self.pos_doc_id,
            "pos_date": self.pos_date,
            "pos_group_id": self.pos_group_id,
            "pos_text": self.pos_text,
        }


def _iso(val: Any) -> str:
    return val.isoformat() if hasattr(val, "isoformat") else str(val)


def build_l2_pairs(
    clean_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    *,
    guarded_doc_ids: Iterable[str] = (),
    splits: tuple[str, ...] = ("train",),
    max_per_split: Mapping[str, int] | None = None,
    seed: int = 42,
) -> list[L2Pair]:
    """Build non-generic subject->body pairs per split, capped to ``max_per_split``."""
    guarded = set(guarded_doc_ids)
    allowed_splits = set(splits)
    thr_map = threads_df.set_index("doc_id")["group_id"].to_dict()

    candidates_by_split: dict[str, list[L2Pair]] = {s: [] for s in splits}
    ordered = clean_df.sort_values(["date", "doc_id"], kind="stable")

    for row in ordered.to_dict("records"):
        did = str(row["doc_id"])
        if did in guarded or did not in thr_map:
            continue
        gid = str(thr_map[did])
        sp = group_splits.get(gid)
        if sp not in allowed_splits:
            continue
        subj = normalize_subject(str(row.get("subject") or ""))
        if not subj or subj in GENERIC or len(subj) < 4:
            continue
        body = str(row.get("body") or "").strip()
        if len(body.split()) < MIN_BODY_TOKENS:
            continue

        candidates_by_split[sp].append(
            L2Pair(
                label_id="",
                split=sp,
                query=subj,
                pos_doc_id=did,
                pos_date=_iso(row["date"]),
                pos_group_id=gid,
                pos_text=body,
            )
        )

    rng = random.Random(seed)
    out: list[L2Pair] = []
    idx = 0
    for sp in splits:
        pool = candidates_by_split[sp]
        cap = max_per_split.get(sp) if max_per_split else None
        if cap is not None and len(pool) > cap:
            pool = rng.sample(pool, cap)
            pool.sort(key=lambda p: (p.pos_date, p.pos_doc_id))
        for p in pool:
            idx += 1
            out.append(
                L2Pair(
                    label_id=f"L2-{idx:06d}",
                    split=p.split,
                    query=p.query,
                    pos_doc_id=p.pos_doc_id,
                    pos_date=p.pos_date,
                    pos_group_id=p.pos_group_id,
                    pos_text=p.pos_text,
                )
            )
    return out


def write_jsonl(records: Iterable[Any], path: str | Path) -> None:
    import json

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
