"""Audit OrgMemory's assumptions about the CMU Enron corpus. Streams the tar.gz; nothing is extracted.

    python -I enron_audit.py --tar <enron_mail_20150507.tar.gz> --src <repo>/src \
        --out <repo>/results/enron_stats --audit <audit.json> [--limit N]

Writes the team's standard `make stats` outputs (via orgmemory.ingest.enron_stats) to --out and the
architecture checks (reply links, Q->A pair estimate, versioned groups, change candidates) to --audit.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from datetime import timedelta, timezone
from pathlib import Path

ap = argparse.ArgumentParser()
src_grp = ap.add_mutually_exclusive_group(required=True)
src_grp.add_argument("--tar")
src_grp.add_argument("--parquet", help="folder with the HF mirror parquet files (columns path, raw)")
ap.add_argument("--out", default="results/enron_stats")
ap.add_argument("--audit", default="results/enron_stats/audit.json")
ap.add_argument("--top", type=int, default=30)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--generic-top", type=int, default=50)
args = ap.parse_args()

from orgmemory.ingest import enron_stats  # noqa: E402
from orgmemory.ingest.enron import normalize_subject, parse_message  # noqa: E402

MARKERS = re.compile(
    r"(-{2,}\s*original message\s*-{2,}"
    r"|-{3,}\s*forwarded by"
    r"|^\s*from:[^\n]*\n\s*(?:sent|date):"
    r"|^[^\n]{1,80}\son \d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}(?::\d{2})?\s?[ap]m\s*$"
    r"|^\s*\d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}(?::\d{2})?\s?[ap]m\s*$)",
    re.I | re.M,
)
SUBJECT_LINE = re.compile(r"^\s*subject:.*$", re.I | re.M)
QUESTION = re.compile(r"\?(?:\s|$)")
CUE = re.compile(
    r"\b(revised|postponed|rescheduled|moved (?:to|back|up)|changed (?:to|from)|instead of|no longer|"
    r"correction|cancel+ed|new (?:date|deadline|price|number|time)|"
    r"has been (?:changed|moved|revised|reduced|increased|cancel+ed)|reduced to|increased to|pushed back)\b",
    re.I,
)
AMOUNT = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|mm|m|million|billion|bn)\b)?", re.I)
NON_ALNUM = re.compile(r"[^a-z0-9]")
STOP_SUBJECTS = {"", "hi", "hello", "fyi", "meeting", "update", "question", "questions", "test", "thanks",
                 "thank you", "info", "information", "follow up", "call", "lunch", "status", "hey", "request"}
YEARS = range(1997, 2003)

# record fields
DATE, SENDER, RCPT, SUBJ, IS_REPLY, NTOK, HAS_Q, BKEY, QKEY, CUE_F, AMTS, HAS_QUOTE = range(12)
docs: dict[str, tuple] = {}
users_of: dict[str, set[str]] = defaultdict(set)


def text_key(text: str) -> bytes | None:
    k = NON_ALNUM.sub("", text.lower())[:120]
    return hashlib.blake2b(k.encode(), digest_size=8).digest() if len(k) >= 40 else None


def split_own_quoted(body: str) -> tuple[str, str]:
    m = MARKERS.search(body)
    own, quoted = (body[: m.start()], body[m.start():]) if m else (body, "")
    own = "\n".join(line for line in own.splitlines() if not line.lstrip().startswith(">"))
    return own, quoted


def quoted_original(quoted: str) -> str:
    s = SUBJECT_LINE.search(quoted[:2000])
    if s:
        return quoted[s.end():].lstrip()
    i = quoted.find("\n\n")
    return quoted[i + 2:].lstrip() if i >= 0 else ""


def utc(d):
    if d is None:
        return None
    d = d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)
    return d if d.year in YEARS else None


def raw_items(limit: int | None):
    """(path, raw message) pairs from the CMU tar.gz or the parquet mirror."""
    if args.tar:
        with tarfile.open(args.tar, "r:gz") as tf:
            for ti in tf:
                if ti.isfile() and ti.name.startswith("maildir/"):
                    raw = tf.extractfile(ti).read().decode("utf-8", errors="replace")
                    yield ti.name[len("maildir/"):], raw
    else:
        import pyarrow.parquet as pq
        for f in sorted(Path(args.parquet).glob("*.parquet")):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=["path", "raw"]):
                cols = batch.to_pydict()
                yield from zip(cols["path"], cols["raw"], strict=True)


def stream(limit: int | None):
    """Yield parsed messages for enron_stats.collect, recording one compact row per unique message."""
    for n, (rel, raw) in enumerate(raw_items(limit), 1):
        m = parse_message(raw, rel)
        did = m.doc_id
        if did not in docs:
            own, quoted = split_own_quoted(m.body)
            docs[did] = (
                utc(m.date), m.sender, frozenset(m.to + m.cc), normalize_subject(m.subject), m.is_reply,
                len(own.split()), bool(QUESTION.search(own)), text_key(own),
                text_key(quoted_original(quoted)) if quoted else None, bool(CUE.search(own)),
                frozenset(a.replace(" ", "").lower() for a in AMOUNT.findall(own)[:5]), bool(quoted),
            )
        users_of[did].add(m.user)
        yield m
        if limit and n >= limit:
            return


t0 = time.time()
summary, ranked = enron_stats.collect(stream(args.limit), args.top, progress_every=100_000)
source = f"tar:{Path(args.tar).name}" if args.tar else "hf-mirror:dpdl-benchmark/enron-maildir (raw column)"
enron_stats.write_outputs(summary, ranked, Path(args.out), source)
print(f"pass 1 done in {time.time() - t0:.0f}s: {len(docs):,} unique messages", file=sys.stderr)

selected = set(summary["selected_users"])
subset = {d for d, us in users_of.items() if us & selected}

subject_freq = Counter(r[SUBJ] for r in docs.values())
generic = STOP_SUBJECTS | {s for s, _ in subject_freq.most_common(args.generic_top)}

# ---- reply links -------------------------------------------------------------------------------
by_body = defaultdict(list)
for did, r in docs.items():
    if r[BKEY] and r[DATE]:
        by_body[r[BKEY]].append((r[DATE], did))
for v in by_body.values():
    v.sort()

by_subject = defaultdict(list)
for did, r in docs.items():
    if r[SUBJ] not in generic and r[DATE]:
        by_subject[r[SUBJ]].append((r[DATE], did))
for v in by_subject.values():
    v.sort()


def quote_parent(did):
    r = docs[did]
    if not r[QKEY] or not r[DATE]:
        return None
    best = None
    for d, pid in by_body.get(r[QKEY], ()):
        if pid != did and d <= r[DATE]:
            best = pid
    return best


def subject_parent(did):
    r = docs[did]
    if not r[IS_REPLY] or not r[DATE] or r[SUBJ] in generic:
        return None
    lst = by_subject.get(r[SUBJ], [])
    i = bisect.bisect_left([d for d, _ in lst], r[DATE])
    for d, pid in reversed(lst[:i]):
        if r[DATE] - d > timedelta(days=14):
            break
        if pid != did and r[SENDER] in docs[pid][RCPT]:
            return pid
    return None


links = {"quote": 0, "subject_only": 0, "both": 0, "both_agree": 0}
qa_pairs = {"quote": 0, "subject_only": 0}
for did in subset:
    qp, sp = quote_parent(did), subject_parent(did)
    if qp and sp:
        links["both"] += 1
        links["both_agree"] += qp == sp
    parent, how = (qp, "quote") if qp else (sp, "subject_only") if sp else (None, None)
    if not parent or parent not in subset:
        continue
    links[how] += 1
    p, c = docs[parent], docs[did]
    if p[HAS_Q] and c[NTOK] >= 10 and c[SENDER] != p[SENDER]:
        qa_pairs[how] += 1

# ---- groups: same non-generic subject inside the selected mailboxes ------------------------------
groups = defaultdict(list)
for did in subset:
    r = docs[did]
    if r[DATE] and r[SUBJ] not in generic:
        groups[r[SUBJ]].append((r[DATE], did))

g_multi = g_days = g_week = 0
cue_groups, amount_groups, examples = set(), set(), []
for subj, items in groups.items():
    items.sort()
    if len(items) < 2:
        continue
    g_multi += 1
    days = {d.date() for d, _ in items}
    if len(days) < 2:
        continue
    g_days += 1
    first_day = items[0][0].date()
    if (items[-1][0] - items[0][0]).days >= 7:
        g_week += 1
    if any(docs[did][CUE_F] for d, did in items if d.date() > first_day):
        cue_groups.add(subj)
    amounts_by_day = [docs[did][AMTS] for d, did in items if docs[did][AMTS]]
    if len({a for a in amounts_by_day}) >= 2 and len({d.date() for d, did in items if docs[did][AMTS]}) >= 2:
        amount_groups.add(subj)
    if subj in cue_groups and subj in amount_groups and len(examples) < 8:
        examples.append({"subject": subj, "messages": len(items), "first": str(items[0][0].date()),
                         "last": str(items[-1][0].date())})

candidates = cue_groups | amount_groups
dates = sorted(docs[d][DATE] for d in subset if docs[d][DATE])
audit = {
    "unique_messages_all": len(docs),
    "selected_users": sorted(selected),
    "subset_messages": len(subset),
    "subset_with_plausible_date": len(dates),
    "subset_date_range": [str(dates[0].date()), str(dates[-1].date())] if dates else None,
    "subset_messages_per_year": dict(sorted(Counter(d.year for d in dates).items())),
    "subset_tokens_own_text": sum(docs[d][NTOK] for d in subset),
    "subset_with_quoted_block": sum(docs[d][HAS_QUOTE] for d in subset),
    "subset_reply_subject": sum(docs[d][IS_REPLY] for d in subset),
    "reply_links": links,
    "qa_pair_candidates": qa_pairs,
    "groups_non_generic": len(groups),
    "groups_2plus_messages": g_multi,
    "groups_2plus_days": g_days,
    "groups_span_7plus_days": g_week,
    "change_candidates_cue": len(cue_groups),
    "change_candidates_amount": len(amount_groups),
    "change_candidates_union": len(candidates),
    "change_candidates_both": len(cue_groups & amount_groups),
    "expected_in_test_10pct": round(len(candidates) * 0.1),
    "examples_cue_and_amount": examples,
    "seconds": round(time.time() - t0),
}
Path(args.audit).write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps({k: v for k, v in audit.items() if k not in ("selected_users", "examples_cue_and_amount")},
                 indent=1))
