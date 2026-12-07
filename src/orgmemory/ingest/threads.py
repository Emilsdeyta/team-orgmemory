"""Reply links, threads and groups for the cleaned Enron table (issue #2, docs/ARCHITECTURE.md §3.2).

    python -m orgmemory.ingest.threads [--table data/interim/clean.parquet] [--handcheck 200]

The CMU corpus has no In-Reply-To headers, so a message's parent is rebuilt, most precise rule first:

  1. quote: the text a message quotes (first block of its ``removed`` column, after the header)
     starts with an earlier message's own text, and the quote header's subject, if it has one, is
     the parent's. When several earlier messages carry that text, the quote header's author decides;
     if it cannot, no link is made (a wrong link is worse than none).
  2. subject: an "RE:" message that quotes nothing (a quote whose parent is outside the corpus
     already says the parent is not here); same normalised subject, its sender was a
     recipient of the parent and it goes back to the parent's sender; the latest such message in the
     14 days before. Even so it often picks another message of the same conversation (hand check in
     DATA.md), so exact-parent uses (L1 pairs, reply_to edges) take quote links only.

Replies that quote the same message, when that message is not in the corpus (sent outside the 30
mailboxes), have no parent row but are one conversation: they are put in one thread.
A thread is a connected component of links. A group joins messages that share a non-generic subject
AND a participant (sender or recipient), plus whole threads; the split unit (#3) is built from groups.
Groups do not hold every version of a decision: versions often carry a new subject (DATA.md), so
leakage is guarded separately when labels are built, and change candidates come from content
neighbours, not groups.

Writes ``data/interim/threads.parquet`` (doc_id, parent_id, link_rule, thread_id, group_id; ids are
the doc_id of the earliest member) and ``results/enron_stats/thread_counts.json``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from orgmemory.ingest.enron import normalize_subject

PREFIX = 60  # normalised characters used as the lookup key
MIN_TEXT = 40  # shorter own texts ("Thanks!") are too common to identify a parent on their own
MIN_SHORT = 8  # ... unless the quote header names their author and they are at most 14 days older
MATCH = 300  # characters of the parent that must open the quote
WINDOW = timedelta(days=14)
GENERIC = frozenset(
    {"", "(no subject)", "hi", "hello", "hello!", "hey", "yo", "lunch", "fyi", "meeting", "update", "test",
     "question", "questions", "thanks", "thank you", "congratulations", "vacation", "happy hour", "info",
     "information", "follow up", "call", "status", "request", "re", "fw"}
)  # fmt: skip

_NON_ALNUM = re.compile(r"[^a-z0-9]")
# The line that ends a quote header: its Subject line (mid-line in a one-line Notes header), or an
# attribution without one: "Mark Taylor wrote:", 'From: "Gerald Nemec", on 6/9/00 3:38 PM:'.
_HEADER_END = re.compile(
    r"^(?:[ \t>]*|(?P<who>[^\n]*?)[ \t]{2,})subject:(?P<subject>[^\n]*)\n"
    r"|^(?P<by>[^\n]{3,80}(?:\bwrote:|, on \d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}[^\n]*:))[ \t]*\n",
    re.I | re.M,
)
_HEADER_TAIL = re.compile(r"(?:[ \t]{15}[^\n]*\n)+")  # a column header goes on: "      10:09 AM"
_NEXT_HEADER = re.compile(r"-{5,}\s*original (?:message|text)|-{5,}\s*forwarded by", re.I)


# Attachment markers that a quote holds but the sender's own copy may not: "<< File: a.doc >>",
# "(See attached file: a.doc)", " - Rock_#07.jpg".
_ATTACHMENT = re.compile(
    r"<<[^<>\n]{1,200}>>|\(see attached file:[^)]{0,200}\)|^[ \t>]*- [^\n]{1,80}\.\w{2,4}[ \t]*$", re.I | re.M
)


def norm(text: str) -> str:
    return _NON_ALNUM.sub("", _ATTACHMENT.sub("", text).lower())


def subject_key(subject: str | None) -> str | None:
    """Comparable subject; None (unknown) if absent or MIME-encoded ("=?ANSI_X3.4-1968?Q?...")."""
    if subject is None or "=?" in subject:
        return None
    return norm(normalize_subject(subject.lstrip("?> \t")))


def quoted_parent(removed: str) -> tuple[str, str | None, str]:
    """(header, subject key, text) of the first quoted message in ``removed``; ("", None, "") if none."""
    s = _HEADER_END.search(removed[:3000])
    if not s:
        return "", None, ""
    rest = removed[s.end() :]
    if s["who"] is not None and (tail := _HEADER_TAIL.match(rest)):
        rest = rest[tail.end() :]
    nxt = _NEXT_HEADER.search(rest)
    header = removed[: s.start()] + (s["who"] or s["by"] or "")  # the line itself names the author
    return header.lower(), subject_key(s["subject"]), rest[: nxt.start()] if nxt else rest


def named_in(address: str, header: str) -> bool:
    """The quote header names this sender: their last name (3+ letters) appears in it."""
    last = next((p for p in reversed(address.split("@")[0].split(".")) if p), "")
    return len(last) >= 3 and last in header


class _Union:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def join(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)  # rows are date-sorted: the root is the earliest member

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.p))])


def link(df: pd.DataFrame) -> tuple[list[int | None], list[str | None], list[list[int]], Counter]:
    """Parent row and rule for every row of ``df`` (sorted by date), and sets of sibling replies."""
    stats: Counter[str] = Counter()
    keys = [norm(b) for b in df.body]
    by_prefix: dict[str, list[int]] = defaultdict(list)
    short: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        if len(k) >= MIN_TEXT:
            by_prefix[k[:PREFIX]].append(i)
        elif len(k) >= MIN_SHORT:
            short[k].append(i)
    dates, senders = df.date.tolist(), df.sender.tolist()
    recipients = [set(t) | set(c) for t, c in zip(df["to"], df["cc"], strict=True)]
    parent: list[int | None] = [None] * len(df)
    rule: list[str | None] = [None] * len(df)
    no_guess: set[int] = set()  # a quote that names no parent we hold: the subject rule must not guess
    is_reply = df.subject.str.match(r"^\s*re\s*:", case=False).tolist()
    absent: dict[str, list[int]] = defaultdict(list)  # quoted text of a parent outside the corpus -> replies

    subj_keys = [subject_key(s) for s in df.subject]

    for i, removed in enumerate(df.removed):
        header, qsubj, text = quoted_parent(removed or "")
        q = norm(text)
        if len(q) < MIN_SHORT:
            continue

        to_me = recipients[i] if re.search(r"\byou wrote:", header) else set()  # "At 08:05 AM, you wrote:"

        def names(j: int, header: str = header, to_me: set = to_me) -> bool:
            return named_in(senders[j], header) or senders[j] in to_me

        def fits(j: int, qsubj: str | None = qsubj) -> bool:  # the quote header's subject is the parent's
            s = subj_keys[j]  # the quoted one may be cut short by line wrapping
            return qsubj is None or s is None or qsubj == s or (len(qsubj) >= 15 and s.startswith(qsubj))

        # a parent with 40-59 characters of text is keyed by all of it
        near = {j for n in range(MIN_TEXT, PREFIX + 1) for j in by_prefix.get(q[:n], ())}
        same_text = [j for j in near if dates[j] <= dates[i] and j != i and q.startswith(keys[j][:MATCH])]
        cands = [j for j in same_text if fits(j)]  # a daily "Please see attached" has a new subject each day
        if not same_text:  # a short parent ("Thanks, will do") is common text: author and date must fit too
            cands = [
                j for n in range(MIN_SHORT, MIN_TEXT) for j in short.get(q[:n], ())
                if j != i and timedelta(0) <= dates[i] - dates[j] <= WINDOW and names(j) and fits(j)
            ]  # fmt: skip
        if not cands:
            stats["quote_parent_not_in_corpus"] += 1
            stats["quote_same_text_other_subject"] += bool(same_text)
            no_guess.add(i)  # its parent is known to be outside the corpus
            if is_reply[i] and len(q) >= MIN_TEXT:
                absent[q[:MATCH]].append(i)
            continue
        if len({senders[j] for j in cands}) > 1:
            cands = [j for j in cands if names(j)]
            if len({senders[j] for j in cands}) != 1:
                stats["quote_ambiguous_skipped"] += 1
                no_guess.add(i)
                continue
        parent[i], rule[i] = max(cands, key=lambda j: dates[j]), "quote"  # a re-send: the latest copy

    subj = [normalize_subject(s) for s in df.subject]
    by_subject: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(subj):
        if parent[i] is None and i not in no_guess and is_reply[i] and s not in GENERIC:
            prior = [j for j in by_subject.get(s, ()) if dates[i] - dates[j] <= WINDOW]
            ok = (
                j for j in reversed(prior)
                if senders[i] in recipients[j] and senders[j] in recipients[i] and senders[i] != senders[j]
            )  # fmt: skip
            hit = next(ok, None)
            if hit is not None:
                parent[i], rule[i] = hit, "subject"
        by_subject[s].append(i)
    stats.update(r for r in rule if r)
    siblings = []  # replies to one absent message, each within 14 days of the last: one conversation
    for rows in absent.values():
        chunks = [[rows[0]]]
        for i in rows[1:]:
            if dates[i] - dates[chunks[-1][-1]] > WINDOW:
                chunks.append([])
            chunks[-1].append(i)
        siblings += [c for c in chunks if len(c) > 1]
    stats["replies_joined_by_absent_parent"] = sum(map(len, siblings))
    return parent, rule, siblings, stats


def groups(df: pd.DataFrame, thread_root: np.ndarray) -> np.ndarray:
    """Threads joined by a shared non-generic subject and a shared participant."""
    u = _Union(len(df))
    for i, r in enumerate(thread_root):
        u.join(i, int(r))
    last_seen: dict[tuple[str, str], int] = {}
    for i, (s, snd, to, cc) in enumerate(zip(df.subject.map(normalize_subject), df.sender, df["to"], df["cc"],
                                             strict=True)):  # fmt: skip
        if s in GENERIC:
            continue
        for p in {snd, *to, *cc}:
            if (s, p) in last_seen:
                u.join(i, last_seen[(s, p)])
            last_seen[(s, p)] = i
    return u.labels()


def _sizes(labels: np.ndarray) -> dict:
    c = np.array(sorted(Counter(labels.tolist()).values()))
    return {
        "count": int(len(c)), "singletons": int((c == 1).sum()), "messages_in_multi": int(c[c > 1].sum()),
        "median": int(np.median(c)), "p99": int(np.percentile(c, 99)), "largest": c[::-1][:5].tolist(),
    }  # fmt: skip


def build(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.sort_values(["date", "doc_id"]).reset_index(drop=True)
    parent, rule, siblings, stats = link(df)
    u = _Union(len(df))
    for i, p in enumerate(parent):
        if p is not None:
            u.join(i, p)
    for rows in siblings:
        for i in rows[1:]:
            u.join(rows[0], i)
    thread = u.labels()
    group = groups(df, thread)
    ids = df.doc_id.to_numpy()
    out = pd.DataFrame({
        "doc_id": ids,
        "parent_id": [ids[p] if p is not None else None for p in parent],
        "link_rule": rule,
        "thread_id": ids[thread],
        "group_id": ids[group],
    })  # fmt: skip
    counts = {
        "messages": len(df),
        "links": dict(sorted(stats.items())),
        "threads": _sizes(thread),
        "groups": _sizes(group),
    }
    return out, counts


def handcheck(df: pd.DataFrame, out: pd.DataFrame, n: int, path: str, seed: int = 42) -> None:
    """``n`` random links as a checklist. The file stays in data/; only the result goes into issue #2."""
    rows = df.set_index("doc_id")
    lines = [f"# Hand check of {n} reply links (seed {seed})", "",
             "Is PARENT the message CHILD answers or forwards? Tick yes / no / can't tell.", ""]  # fmt: skip
    sample = out[out.parent_id.notna()].sort_values("doc_id").sample(n=n, random_state=seed)
    for k, r in enumerate(sample.itertuples(), 1):
        c, p = rows.loc[r.doc_id], rows.loc[r.parent_id]
        lines += [f"## {k}. rule: {r.link_rule}", ""]
        child = c.body + "\n\n[quoted]\n" + (c.removed or "")[:800]
        for name, m, text in (("PARENT", p, p.body), ("CHILD", c, child)):
            head = f"**{name}** {m.date:%Y-%m-%d %H:%M} · {m.sender} · {m.subject}"
            lines += [head, "```text", text.strip()[:1500], "```", ""]
        lines += ["- [ ] yes  - [ ] no  - [ ] can't tell", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", default="data/interim/clean.parquet")
    ap.add_argument("--out", default="data/interim/threads.parquet")
    ap.add_argument("--counts", default="results/enron_stats/thread_counts.json")
    ap.add_argument("--handcheck", type=int, default=0, help="also write N random links to data/interim/")
    args = ap.parse_args(argv)

    cols = ["doc_id", "date", "sender", "to", "cc", "subject", "body", "removed"]
    df = pd.read_parquet(args.table, columns=cols)
    out, counts = build(df)
    out.to_parquet(args.out, index=False)
    Path(args.counts).write_text(json.dumps(counts, indent=2) + "\n")
    if args.handcheck:
        handcheck(df, out, args.handcheck, f"data/interim/handcheck_links_{args.handcheck}.md")
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
