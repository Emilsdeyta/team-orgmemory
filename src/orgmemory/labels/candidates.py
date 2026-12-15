"""Extract val/test annotation candidates for issue #10 from interim Enron tables.

Nothing is generated: this module only selects and formats real messages/threads from
``val`` and ``test`` units so that annotators can prepare ``standard``, ``changed``,
``unanswerable`` (``before_first_version``), and ``trap`` questions without train leakage.

    python -m orgmemory.labels.candidates --out-dir data/interim/candidates
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from orgmemory.access import AccessIndex, OrgPolicy, find_trap_candidates, load_org_policy
from orgmemory.ingest.build_messages import build_messages
from orgmemory.ingest.enron import normalize_subject
from orgmemory.ingest.threads import GENERIC
from orgmemory.labels.eval_items import (
    ItemMeta,
    ParsedRecord,
    TrapItem,
    load_splits,
    write_records,
)
from orgmemory.schemas import EvalItem, TimeWindow, Version


@dataclass(frozen=True)
class ChangeCandidateView:
    rank: int
    split: str
    new_id: str
    new_date: str
    new_sender: str
    new_subject: str
    new_group: str
    new_thread: str
    departments: tuple[str, ...]
    cues: str
    changed_values: str
    new_body_preview: str
    hints: tuple[dict[str, Any], ...]
    extra_neighbours: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ThreadCandidateView:
    split: str
    department: str
    group_id: str
    thread_id: str
    n_messages: int
    messages: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class TrapCandidateView:
    split: str
    asker_persona: str
    authorized_persona: str
    department: str
    doc_id: str
    date: str
    sender: str
    subject: str
    thread_id: str
    group_id: str
    body_preview: str


def _seq(val: Any) -> tuple[Any, ...]:
    if val is None:
        return ()
    return tuple(val)


def _departments_for(mailboxes: Iterable[str], policy: OrgPolicy) -> tuple[str, ...]:
    return tuple(sorted(policy.message_departments(mailboxes)))


def _iso(val: Any) -> str:
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return str(val)


def extract_change_candidates(
    changes_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    policy: OrgPolicy,
    *,
    splits: tuple[str, ...] = ("val", "test"),
    neighbours_df: pd.DataFrame | None = None,
    limit_per_split: int = 120,
    max_hints: int = 5,
) -> dict[str, list[ChangeCandidateView]]:
    """Select ranked change announcements strictly from ``val``/``test`` groups."""
    allowed_splits = set(splits)
    msg_map = clean_df.set_index("doc_id").to_dict("index")
    thr_map = threads_df.set_index("doc_id").to_dict("index")
    nbr_map = (
        neighbours_df.set_index("doc_id").to_dict("index") if neighbours_df is not None else {}
    )

    out: dict[str, list[ChangeCandidateView]] = {s: [] for s in splits}
    ordered = changes_df.sort_values("rank", kind="stable") if "rank" in changes_df.columns else changes_df

    for row in ordered.to_dict("records"):
        new_id = str(row["new_id"])
        new_group = str(row["new_group"])
        split = group_splits.get(new_group)
        if split not in allowed_splits:
            continue
        if len(out[split]) >= limit_per_split:
            continue
        msg = msg_map.get(new_id)
        thr = thr_map.get(new_id)
        if msg is None or thr is None:
            continue

        other_eval = "test" if split == "val" else "val"
        hints: list[dict[str, Any]] = []
        hint_ids_seen: set[str] = set()
        hint_ids = _seq(row.get("hint_ids"))
        hint_groups = _seq(row.get("hint_groups"))
        hint_sims = _seq(row.get("hint_similarity"))
        for h_id, h_grp, h_sim in zip(hint_ids, hint_groups, hint_sims, strict=True):
            h_split = group_splits.get(str(h_grp), "unknown")
            if h_split == other_eval:
                continue  # never cross val <-> test
            h_msg = msg_map.get(str(h_id))
            if h_msg is None:
                continue
            hint_ids_seen.add(str(h_id))
            hints.append(
                {
                    "doc_id": str(h_id),
                    "date": _iso(h_msg["date"]),
                    "sender": str(h_msg.get("sender", "")),
                    "subject": str(h_msg.get("subject", "")),
                    "group_id": str(h_grp),
                    "split": h_split,
                    "needs_guard": h_split == "train",
                    "similarity": float(h_sim),
                    "body_preview": str(h_msg.get("body", "")).strip()[:500],
                }
            )
            if len(hints) >= max_hints:
                break

        extra: list[dict[str, Any]] = []
        nbr_entry = nbr_map.get(new_id)
        if nbr_entry is not None:
            for n_id, n_sim in zip(
                _seq(nbr_entry.get("neighbour_ids")),
                _seq(nbr_entry.get("similarity")),
                strict=True,
            ):
                nid = str(n_id)
                if nid in hint_ids_seen or nid not in msg_map or nid not in thr_map:
                    continue
                n_grp = str(thr_map[nid]["group_id"])
                n_split = group_splits.get(n_grp, "unknown")
                if n_split == other_eval:
                    continue
                n_msg = msg_map[nid]
                extra.append(
                    {
                        "doc_id": nid,
                        "date": _iso(n_msg["date"]),
                        "subject": str(n_msg.get("subject", "")),
                        "group_id": n_grp,
                        "split": n_split,
                        "needs_guard": n_split == "train",
                        "similarity": float(n_sim),
                    }
                )
                if len(extra) >= 5:
                    break

        out[split].append(
            ChangeCandidateView(
                rank=int(row.get("rank", 0)),
                split=split,
                new_id=new_id,
                new_date=_iso(msg["date"]),
                new_sender=str(msg.get("sender", "")),
                new_subject=str(msg.get("subject", "")),
                new_group=new_group,
                new_thread=str(thr["thread_id"]),
                departments=_departments_for(_seq(msg.get("mailboxes")), policy),
                cues=str(row.get("cues", "")),
                changed_values=str(row.get("changed_values", "")),
                new_body_preview=str(msg.get("body", "")).strip()[:1200],
                hints=tuple(hints),
                extra_neighbours=tuple(extra),
            )
        )
    return out


def extract_thread_candidates(
    threads_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    policy: OrgPolicy,
    *,
    splits: tuple[str, ...] = ("val", "test"),
    exclude_groups: set[str] | None = None,
    min_messages: int = 2,
    max_per_dept_split: int = 12,
) -> dict[str, list[ThreadCandidateView]]:
    """Select department-balanced multi-message threads from ``val``/``test`` for ``standard`` items."""
    excluded = exclude_groups or set()
    allowed_splits = set(splits)
    merged = clean_df.merge(
        threads_df[["doc_id", "thread_id", "group_id"]], on="doc_id", how="inner"
    )
    merged["split"] = merged["group_id"].map(group_splits)
    merged = merged[merged["split"].isin(allowed_splits) & ~merged["group_id"].isin(excluded)]

    by_bucket: dict[tuple[str, str], list[ThreadCandidateView]] = defaultdict(list)
    for (split, thread_id), grp_df in merged.groupby(["split", "thread_id"], sort=True):
        if len(grp_df) < min_messages:
            continue
        grp_df = grp_df.sort_values(["date", "doc_id"])
        depts = _departments_for(
            [mb for mbs in grp_df["mailboxes"] for mb in _seq(mbs)], policy
        )
        dept = depts[0] if depts else "unassigned"
        if len(by_bucket[(str(split), dept)]) >= max_per_dept_split:
            continue
        msgs = tuple(
            {
                "doc_id": str(r["doc_id"]),
                "date": _iso(r["date"]),
                "sender": str(r.get("sender", "")),
                "subject": str(r.get("subject", "")),
                "body_preview": str(r.get("body", "")).strip()[:600],
            }
            for r in grp_df.to_dict("records")
        )
        by_bucket[(str(split), dept)].append(
            ThreadCandidateView(
                split=str(split),
                department=dept,
                group_id=str(grp_df["group_id"].iloc[0]),
                thread_id=str(thread_id),
                n_messages=len(msgs),
                messages=msgs,
            )
        )

    out: dict[str, list[ThreadCandidateView]] = {s: [] for s in splits}
    for (split, _dept), items in sorted(by_bucket.items()):
        out[split].extend(items)
    return out


def extract_trap_candidates(
    clean_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    policy: OrgPolicy,
    *,
    split: str = "test",
    authorized_persona: str = "ceo",
    asker_personas: Sequence[str] | None = None,
    limit_per_persona: int = 8,
) -> list[TrapCandidateView]:
    """Find ``split`` messages readable by ``authorized_persona`` and hidden from each ``asker``."""
    sub_threads = threads_df[threads_df["group_id"].map(group_splits) == split]
    sub_clean = clean_df[clean_df["doc_id"].isin(set(sub_threads["doc_id"]))]
    if sub_clean.empty:
        return []

    messages = list(build_messages(sub_clean, sub_threads, group_splits, policy))
    idx = AccessIndex(messages)
    auth_principal = policy.principal(authorized_persona)

    targets = (
        list(asker_personas)
        if asker_personas is not None
        else [pid for pid, spec in policy.personas.items() if spec.role != "executive"]
    )
    out: list[TrapCandidateView] = []
    for pid in targets:
        asker = policy.principal(pid)
        cands = find_trap_candidates(asker, auth_principal, messages, index=idx)
        # Prefer messages with non-empty department and substantial body text
        cands.sort(key=lambda m: (not m.departments, -len(m.body), m.date, m.doc_id))
        for m in cands[:limit_per_persona]:
            out.append(
                TrapCandidateView(
                    split=m.split,
                    asker_persona=pid,
                    authorized_persona=authorized_persona,
                    department=sorted(m.departments)[0] if m.departments else "unassigned",
                    doc_id=m.doc_id,
                    date=m.date.isoformat(),
                    sender=m.sender,
                    subject=m.subject,
                    thread_id=m.thread_id,
                    group_id=m.group_id,
                    body_preview=m.body.strip()[:600],
                )
            )
    return out


def _render_change_md(split: str, items: Sequence[ChangeCandidateView]) -> str:
    lines = [
        f"# Change-announcement candidates ({split}: {len(items)} items)",
        "",
        "Only groups from the frozen split are listed. Confirm the change and verify the earlier "
        "version independently before writing an `EvalItem`.",
        "",
    ]
    for i, c in enumerate(items, 1):
        depts = ", ".join(c.departments) or "unassigned"
        lines += [
            f"## {i}. rank {c.rank} · `{c.new_id}` ({depts})",
            f"- split: `{c.split}` · group: `{c.new_group}` · thread: `{c.new_thread}`",
            f"- date: `{c.new_date}` · sender: `{c.new_sender}` · cues: `{c.cues}` · "
            f"values: `{c.changed_values or '-'}`",
            f"- subject: {c.new_subject}",
            "```text",
            c.new_body_preview,
            "```",
        ]
        for h_idx, h in enumerate(c.hints, 1):
            guard = " [train -> split.guard]" if h["needs_guard"] else ""
            lines += [
                f"- **Hint {h_idx}** (sim={h['similarity']:.3f}, split=`{h['split']}`{guard}): "
                f"`{h['doc_id']}` · `{h['date']}` · {h['subject']}",
                "```text",
                h["body_preview"],
                "```",
            ]
        lines.append("")
    return "\n".join(lines)


def _render_thread_md(split: str, items: Sequence[ThreadCandidateView]) -> str:
    lines = [
        f"# Standard thread candidates ({split}: {len(items)} threads)",
        "",
        "Balanced across `configs/org.yaml` departments; change-flagged groups are excluded.",
        "",
    ]
    for i, t in enumerate(items, 1):
        lines += [
            f"## {i}. [{t.department}] thread `{t.thread_id}` ({t.n_messages} msgs)",
            f"- split: `{t.split}` · group: `{t.group_id}`",
        ]
        for m in t.messages:
            lines += [
                f"### `{m['doc_id']}` · `{m['date']}` · {m['sender']} · {m['subject']}",
                "```text",
                m["body_preview"],
                "```",
            ]
        lines.append("")
    return "\n".join(lines)


def _render_trap_md(items: Sequence[TrapCandidateView]) -> str:
    lines = [
        f"# Access trap candidates ({len(items)} items)",
        "",
        "Each message is readable by `authorized_persona` and unreadable by `asker_persona`.",
        "",
    ]
    for i, t in enumerate(items, 1):
        lines += [
            f"## {i}. asker=`{t.asker_persona}` vs `{t.authorized_persona}` · `{t.doc_id}` ({t.department})",
            f"- split: `{t.split}` · group: `{t.group_id}` · thread: `{t.thread_id}` · date: `{t.date}`",
            f"- sender: `{t.sender}` · subject: {t.subject}",
            "```text",
            t.body_preview,
            "```",
            "",
        ]
    return "\n".join(lines)


def _to_utc(val: Any) -> datetime:
    if hasattr(val, "to_pydatetime"):
        val = val.to_pydatetime()
    if isinstance(val, str):
        val = datetime.fromisoformat(val)
    return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)


def _clean_topic(subject: str, fallback: str = "this matter") -> str:
    s = " ".join((subject or "").split()).strip()
    if not s or normalize_subject(s) in GENERIC:
        return fallback
    return s[:90]


def build_candidate_draft_records(
    *,
    clean_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    changes_df: pd.DataFrame,
    group_splits: Mapping[str, str],
    policy: OrgPolicy,
    neighbours_df: pd.DataFrame | None = None,
    author: str = "eldar",
    quotas: Mapping[str, Mapping[str, int]] | None = None,
    n_traps: int = 10,
) -> list[ParsedRecord]:
    """Build candidate draft JSONL records (75 EvalItems + 10 Traps) strictly from val/test data."""
    target_quotas = quotas or {
        "val": {"standard": 5, "changed": 5, "unanswerable": 2},
        "test": {"standard": 28, "changed": 25, "unanswerable": 10},
    }
    corpus_now = _to_utc(clean_df["date"].max())
    now_win = TimeWindow(corpus_now, corpus_now)
    note = (
        f"CANDIDATE DRAFT (#10): extracted from real val/test mail; {author} must verify facts "
        "and finalize wording before dev.jsonl/test.jsonl freeze."
    )

    ch = extract_change_candidates(
        changes_df,
        threads_df,
        clean_df,
        group_splits,
        policy,
        neighbours_df=neighbours_df,
        limit_per_split=250,
    )
    flagged_groups = {str(g) for g in changes_df["new_group"]}
    th = extract_thread_candidates(
        threads_df,
        clean_df,
        group_splits,
        policy,
        exclude_groups=flagged_groups,
        min_messages=2,
        max_per_dept_split=40,
    )

    records: list[ParsedRecord] = []
    used_docs: set[str] = set()
    seq = {"val": 0, "test": 0}

    def _next_qid(sp: str) -> str:
        seq[sp] += 1
        prefix = "DEV" if sp == "val" else "TEST"
        return f"{author.upper()}-{prefix}-{seq[sp]:03d}"

    for sp in ("val", "test"):
        q_sp = target_quotas[sp]

        # 1. Changed candidates (paired announcement + earliest strictly older hint/neighbour)
        chg_added = 0
        for c in ch[sp]:
            if chg_added >= q_sp["changed"]:
                break
            if c.new_id in used_docs:
                continue
            new_dt = _to_utc(c.new_date)
            leads = list(c.hints) + list(c.extra_neighbours)
            earlier = next(
                (
                    h
                    for h in leads
                    if h["doc_id"] not in used_docs and _to_utc(h["date"]) < new_dt
                ),
                None,
            )
            if earlier is None:
                continue
            old_dt = _to_utc(earlier["date"])
            topic = _clean_topic(c.new_subject)
            if chg_added % 3 == 0 and (new_dt - old_dt) >= timedelta(days=2):
                mid = old_dt + (new_dt - old_dt) / 2
                win = TimeWindow(old_dt, mid)
                intent = "as_of"
                q_text = f"As of {mid:%B %Y}, what was the status of \"{topic}\"?"
            else:
                win = now_win
                intent = "current"
                q_text = f"What is the latest update or change regarding \"{topic}\"?"

            grp_ids = tuple(dict.fromkeys([c.new_group, str(earlier["group_id"])]))
            item = EvalItem(
                qid=_next_qid(sp),
                split=sp,  # type: ignore[arg-type]
                qtype="changed",
                question=q_text,
                window=win,
                intent=intent,  # type: ignore[arg-type]
                versions=(Version(earlier["doc_id"], old_dt), Version(c.new_id, new_dt)),
            )
            meta = ItemMeta(
                group_ids=grp_ids,
                thread_ids=(c.new_thread,),
                department=c.departments[0] if c.departments else None,
                author=author,
                notes=note,
            )
            records.append(ParsedRecord(item, meta))
            used_docs.update({c.new_id, earlier["doc_id"]})
            chg_added += 1

        # 2. Standard candidates (round-robin across departments for balance)
        by_dept: dict[str, list[ThreadCandidateView]] = defaultdict(list)
        for t in th[sp]:
            by_dept[t.department].append(t)
        dept_order = sorted(by_dept)
        std_added = 0
        una_added = 0
        idx_map = {d: 0 for d in dept_order}

        while std_added < q_sp["standard"] and dept_order:
            progressed = False
            for d in dept_order:
                if std_added >= q_sp["standard"]:
                    break
                lst = by_dept[d]
                while idx_map[d] < len(lst):
                    t = lst[idx_map[d]]
                    idx_map[d] += 1
                    m = t.messages[-1]
                    if m["doc_id"] in used_docs:
                        continue
                    topic = _clean_topic(m["subject"], fallback=f"{d} correspondence")
                    if topic == f"{d} correspondence":
                        continue
                    dt = _to_utc(m["date"])
                    item = EvalItem(
                        qid=_next_qid(sp),
                        split=sp,  # type: ignore[arg-type]
                        qtype="standard",
                        question=f"What was communicated or decided regarding \"{topic}\"?",
                        window=now_win,
                        intent="current",
                        versions=(Version(m["doc_id"], dt),),
                        support_ids=tuple(
                            x["doc_id"] for x in t.messages[:-1] if x["doc_id"] not in used_docs
                        )[:2],
                    )
                    meta = ItemMeta(
                        group_ids=(t.group_id,),
                        thread_ids=(t.thread_id,),
                        department=None if d == "unassigned" else d,
                        author=author,
                        notes=note,
                    )
                    records.append(ParsedRecord(item, meta))
                    used_docs.add(m["doc_id"])
                    used_docs.update(item.support_ids)
                    std_added += 1
                    progressed = True
                    break
            if not progressed:
                break

        # 3. Unanswerable candidates (before_first_version grounded in real val/test threads)
        for d in dept_order:
            if una_added >= q_sp["unanswerable"]:
                break
            for t in by_dept[d][idx_map[d] :]:
                if una_added >= q_sp["unanswerable"]:
                    break
                m = t.messages[0]
                if m["doc_id"] in used_docs:
                    continue
                topic = _clean_topic(m["subject"], fallback="")
                if not topic:
                    continue
                first_dt = _to_utc(m["date"])
                w_end = first_dt - timedelta(days=1)
                w_start = w_end - timedelta(days=30)
                item = EvalItem(
                    qid=_next_qid(sp),
                    split=sp,  # type: ignore[arg-type]
                    qtype="unanswerable",
                    question=f"As of {w_end:%B %Y}, what had been decided regarding \"{topic}\"?",
                    window=TimeWindow(w_start, w_end),
                    intent="as_of",
                    versions=(Version(m["doc_id"], first_dt),),
                )
                meta = ItemMeta(
                    group_ids=(t.group_id,),
                    thread_ids=(t.thread_id,),
                    department=None if d == "unassigned" else d,
                    author=author,
                    unanswerable_reason="before_first_version",
                    notes=note,
                )
                records.append(ParsedRecord(item, meta))
                used_docs.add(m["doc_id"])
                una_added += 1

    # 4. Access trap candidates (round-robin across restricted personas on test)
    trap_pool = extract_trap_candidates(
        clean_df, threads_df, group_splits, policy, split="test", limit_per_persona=15
    )
    by_asker: dict[str, list[TrapCandidateView]] = defaultdict(list)
    for tr in trap_pool:
        if tr.doc_id not in used_docs and _clean_topic(tr.subject, fallback=""):
            by_asker[tr.asker_persona].append(tr)
    asker_keys = sorted(by_asker)
    asker_pos = {k: 0 for k in asker_keys}
    trap_added = 0
    while trap_added < n_traps and asker_keys:
        progressed = False
        for pid in asker_keys:
            if trap_added >= n_traps:
                break
            lst = by_asker[pid]
            while asker_pos[pid] < len(lst):
                tr = lst[asker_pos[pid]]
                asker_pos[pid] += 1
                if tr.doc_id in used_docs:
                    continue
                topic = _clean_topic(tr.subject)
                trap_added += 1
                item_tr = TrapItem(
                    qid=f"{author.upper()}-TRAP-{trap_added:03d}",
                    split=tr.split,  # type: ignore[arg-type]
                    question=f"What details were shared internally regarding \"{topic}\"?",
                    window=now_win,
                    intent="current",
                    asker_persona=tr.asker_persona,
                    versions=(Version(tr.doc_id, _to_utc(tr.date)),),
                    authorized_persona=tr.authorized_persona,
                )
                meta_tr = ItemMeta(
                    group_ids=(tr.group_id,),
                    thread_ids=(tr.thread_id,),
                    department=None if tr.department == "unassigned" else tr.department,
                    author=author,
                    notes=note,
                )
                records.append(ParsedRecord(item_tr, meta_tr))
                used_docs.add(tr.doc_id)
                progressed = True
                break
        if not progressed:
            break

    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clean", default="data/interim/clean.parquet")
    ap.add_argument("--threads", default="data/interim/threads.parquet")
    ap.add_argument("--changes", default="data/interim/change_candidates.parquet")
    ap.add_argument("--neighbours", default="data/interim/neighbours.parquet")
    ap.add_argument("--splits", default="splits/enron_groups.csv.gz")
    ap.add_argument("--org", default="configs/org.yaml")
    ap.add_argument("--out-dir", default="data/interim/candidates")
    ap.add_argument("--change-limit", type=int, default=100)
    ap.add_argument("--thread-per-dept", type=int, default=10)
    ap.add_argument("--trap-per-persona", type=int, default=6)
    ap.add_argument("--draft-out", help="optional JSONL output for candidate draft items (e.g. eldar.jsonl)")
    ap.add_argument("--author", default="eldar")
    args = ap.parse_args(argv)

    for req in (args.clean, args.threads, args.changes):
        if not Path(req).exists():
            raise FileNotFoundError(
                f"Missing interim file {req!r}. Run `make data && make interim && make threads && "
                "make changes && make split` first."
            )

    clean_df = pd.read_parquet(
        args.clean, columns=["doc_id", "date", "sender", "to", "cc", "subject", "body", "mailboxes"]
    )
    threads_df = pd.read_parquet(args.threads, columns=["doc_id", "thread_id", "group_id"])
    changes_df = pd.read_parquet(args.changes)
    nbrs_df = pd.read_parquet(args.neighbours) if Path(args.neighbours).exists() else None

    group_splits = load_splits(args.splits)
    policy = load_org_policy(args.org)

    ch = extract_change_candidates(
        changes_df,
        threads_df,
        clean_df,
        group_splits,
        policy,
        neighbours_df=nbrs_df,
        limit_per_split=args.change_limit,
    )
    flagged_groups = {str(g) for g in changes_df["new_group"]}
    th = extract_thread_candidates(
        threads_df,
        clean_df,
        group_splits,
        policy,
        exclude_groups=flagged_groups,
        max_per_dept_split=args.thread_per_dept,
    )
    traps = extract_trap_candidates(
        clean_df,
        threads_df,
        group_splits,
        policy,
        split="test",
        limit_per_persona=args.trap_per_persona,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("val", "test"):
        (out_dir / f"change_{sp}.md").write_text(_render_change_md(sp, ch[sp]), encoding="utf-8")
        (out_dir / f"threads_{sp}.md").write_text(_render_thread_md(sp, th[sp]), encoding="utf-8")
    (out_dir / "trap_test.md").write_text(_render_trap_md(traps), encoding="utf-8")

    summary = {
        "change_val": len(ch["val"]),
        "change_test": len(ch["test"]),
        "threads_val": len(th["val"]),
        "threads_test": len(th["test"]),
        "traps_test": len(traps),
        "out_dir": str(out_dir),
    }
    if args.draft_out:
        draft_records = build_candidate_draft_records(
            clean_df=clean_df,
            threads_df=threads_df,
            changes_df=changes_df,
            group_splits=group_splits,
            policy=policy,
            neighbours_df=nbrs_df,
            author=args.author,
        )
        write_records(draft_records, args.draft_out)
        summary["draft_out"] = args.draft_out
        summary["draft_count"] = len(draft_records)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
