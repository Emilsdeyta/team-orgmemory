"""Change candidates: messages that announce a change of a decision, with earlier messages as hints.

Groups rarely hold both versions of a decision (ARCHITECTURE §3.2), so pairs come from content
neighbours: each message's 10 most similar earlier messages within 18 months (TF-IDF). A pair counts
when the later message says a change in words the earlier one does not use ("has been extended",
"cancelled", "instead"), near the top of the message, and that part shares rare words with the earlier
message. Newsletters, recurring reports and very short messages are skipped. The later message is an
announcement; its earlier messages are hints for where the old version may be.

The group of every announcement is flagged; the split (#3) is stratified by that flag.
The script proposes; people decide and write the questions. Nothing is generated.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from orgmemory.ingest.threads import subject_key

K = 10  # neighbours per message
HORIZON = np.timedelta64(548, "D")  # 18 months
BLOCK = 1000  # rows per similarity block (memory: BLOCK x window columns, float32)
TEXT_CHARS = 4000  # own text used for similarity

MIN_WORDS = 15  # both messages: "FYI" or "looks good" cannot state a decision
MIN_SIM = 0.3  # a pair with a change cue only
MIN_SIM_VALUE = 0.2  # a pair where a date, amount or percentage changes next to the cue
CUE_WITHIN = 1500  # the change is said near the top, not deep in a digest or a forwarded article
MIN_SHARED = 2  # rare words the text around the cue shares with the earlier message
REPORT_WEEKS = 8  # a sender who sends the same subject (digits ignored) in this many weeks sends a report

# A change said in words. The later message must use a cue the earlier one does not. "Revised" is left out:
# in Enron mail it nearly always means a new draft of a document ("attached is the revised agreement").
NEAR = 150  # characters around a cue searched for a changed value and shared words
CUES = {
    "correction": r"correct(?:ed|ion)\b",
    "changed": r"(?:has|have|was|were|been) changed|changed (?:to|from)|change (?:to|from|in) the",
    "instead": r"instead of|instead\b",
    "no longer": r"no longer",
    "postponed": r"postpon(?:e|ed|ing|ement)\b",
    "rescheduled": r"re-?schedul(?:e|ed|ing)\b",
    "moved": r"(?:moved|move|moving) (?:to|up|back|from)\b",
    "pushed back": r"push(?:ed)? (?:back|out)\b",
    "delayed": r"delayed\b",
    "cancelled": r"cancel(?:l?ed|lation|ling)\b|called off",
    "extended": r"(?:been|was|is) extended\b|extend(?:ed|ing) the (?:deadline|date|term)",
    "replaces": r"supersed(?:e|es|ed)\b|replac(?:es|ed) (?:the|my|our)\b",
    "new value": r"\bnew (?:date|time|deadline|price|location|start date|schedule)\b",
}
_CUE = re.compile("|".join(rf"(?P<c{i}>\b{p})" for i, p in enumerate(CUES.values())), re.I)
_CUE_NAMES = list(CUES)

_MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
                "october", "november", "december"]  # fmt: skip
_MONTHS = {name[:3]: i for i, name in enumerate(_MONTH_NAMES, 1)}
_MONTH_FORMS = {form for name in _MONTH_NAMES for form in (name, name[:3])} | {"sept"}
# A month name starts with a capital ("May 5", "OCT 12"), so "may 5 people" is not a date.
_DATE = re.compile(
    r"\b(?P<mon>[A-Z][a-zA-Z]{2,8})\.?\s+(?P<day>[0-3]?\d)(?:st|nd|rd|th)?\b(?!\s*(?:%|percent|,\d{3}))"
    r"|\b(?P<m>1[0-2]|0?[1-9])/(?P<d>[0-3]?\d)(?:/(?:\d{2}|\d{4}))?\b"
)
_AMOUNT = re.compile(
    r"\$\s?(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?\s*(?P<mult>million|mm|billion|bn|k|thousand)?\b",
    re.I,
)
_PERCENT = re.compile(r"\b(?P<num>\d+(?:\.\d+)?)\s?(?:%|percent\b)", re.I)
_MULT = {"million": 1e6, "mm": 1e6, "billion": 1e9, "bn": 1e9, "k": 1e3, "thousand": 1e3}
_WORD = re.compile(r"\b[A-Za-z]{2,}\b")


def vectorizer() -> TfidfVectorizer:
    """TF-IDF on subject + own text; words in more than 5% of messages carry no topic."""
    return TfidfVectorizer(
        sublinear_tf=True, min_df=2, max_df=0.05, stop_words="english", dtype=np.float32,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9&'.-]{2,}\b",
    )  # fmt: skip


def neighbours(x, dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row (rows sorted by date), its K most similar strictly earlier rows within HORIZON.

    ``x``: L2-normalised TF-IDF rows. Returns (index, cosine) arrays of shape (n, K); -1 / 0 where
    fewer exist.
    """
    dates = dates.astype("datetime64[s]")
    lo = np.searchsorted(dates, dates - HORIZON, side="left")  # first row inside the horizon
    hi = np.searchsorted(dates, dates, side="left")  # first row with the same date: strictly earlier only
    n = x.shape[0]
    idx = np.full((n, K), -1, np.int64)
    sim = np.zeros((n, K), np.float32)
    for s in range(0, n, BLOCK):
        e = min(s + BLOCK, n)
        c0, c1 = lo[s], hi[e - 1]
        if c1 <= c0:
            continue
        block = (x[s:e] @ x[c0:c1].T).toarray()
        cols = np.arange(c0, c1)
        block[(cols < lo[s:e, None]) | (cols >= hi[s:e, None])] = -1
        k = min(K, c1 - c0)
        top = np.argpartition(-block, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(block, top, 1)
        order = np.argsort(-val, axis=1, kind="stable")
        top, val = np.take_along_axis(top, order, 1), np.take_along_axis(val, order, 1)
        keep = val > 0
        idx[s:e, :k] = np.where(keep, top + c0, -1)
        sim[s:e, :k] = np.where(keep, val, 0)
    return idx, sim


def values(text: str) -> dict[str, set]:
    """Dates (month, day), dollar amounts and percentages stated in ``text``, normalised for comparison."""
    dates = set()
    for m in _DATE.finditer(text):
        if m["mon"]:
            if m["mon"].lower() not in _MONTH_FORMS:
                continue
            mon, day = _MONTHS[m["mon"][:3].lower()], int(m["day"])
        else:
            mon, day = int(m["m"]), int(m["d"])
        if 1 <= day <= 31:
            dates.add((mon, day))
    amounts = set()
    for m in _AMOUNT.finditer(text):
        number = float(m["num"].replace(",", "") + (m["dec"] or ""))
        amounts.add(round(number * _MULT.get((m["mult"] or "").lower(), 1), 2))
    percents = {float(m["num"]) for m in _PERCENT.finditer(text)}
    return {"date": dates, "amount": amounts, "percent": percents}


class Signals(NamedTuple):
    values: dict[str, set]  # every value the message states
    near: dict[str, dict[str, set]]  # cue name -> values stated within NEAR characters of it
    at: dict[str, list[int]]  # cue name -> positions where it is used


def signals(text: str) -> Signals:
    near: dict[str, dict[str, set]] = {}
    at: dict[str, list[int]] = {}
    for m in _CUE.finditer(text):
        name = _CUE_NAMES[int(m.lastgroup[1:])]
        window = values(text[max(0, m.start() - NEAR) : m.end() + NEAR])
        seen = near.setdefault(name, {k: set() for k in window})
        for k, v in window.items():
            seen[k] |= v
        at.setdefault(name, []).append(m.start())
    return Signals(values(text), near, at)


def compare(old: Signals, new: Signals) -> tuple[list[str], list[str]]:
    """(cues the new message uses and the old one does not, kinds of value changed next to those cues).

    A value counts as changed when the new message states it near a new cue, the old message does not
    state it, and the old message states another value of the same kind that the new one drops
    ("extended to Friday, October 12" after "by Wednesday, October 10").
    """
    new_cues = sorted(set(new.near) - set(old.near))
    changed = sorted({
        k for c in new_cues for k, v in new.near[c].items()
        if v - old.values[k] and old.values[k] - new.values[k]
    })  # fmt: skip
    return new_cues, changed


def reports(df: pd.DataFrame) -> np.ndarray:
    """Messages whose sender sends the same subject (digits ignored) in REPORT_WEEKS or more weeks."""
    subject = df["subject"].map(lambda s: re.sub(r"\d+", "", subject_key(s) or ""))
    key = df["sender"] + "\t" + subject
    weeks = df["date"].dt.strftime("%G-%V").groupby(key).transform("nunique")
    return ((subject != "") & (weeks >= REPORT_WEEKS)).to_numpy()


def newsletters(df: pd.DataFrame) -> np.ndarray:
    """Messages from outside senders who never receive mail in the corpus (newsletters, alerts)."""
    received = {a for to, cc in zip(df["to"], df["cc"], strict=True) for a in (*to, *cc)}
    return np.array([not s.endswith("@enron.com") and s not in received for s in df["sender"]])


def _snippet(text: str, at: int) -> str:
    return re.sub(r"\s+", " ", text[max(0, at - NEAR) : at + 2 * NEAR]).strip()


def candidates(df: pd.DataFrame, group: np.ndarray) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Change announcements in ``df`` (sorted by date) with their hints, and the funnel of pair counts.

    One row per later message that announces a change. Its candidate earlier messages are hints, most
    similar first: in a hand check the hint was the version that changed in only a small share, so an
    annotator confirms the announcement and then looks for the earlier version (DATA.md).
    """
    text = (df["subject"].fillna("") + "\n" + df["body"]).tolist()
    vec = vectorizer()
    x = vec.fit_transform([t[:TEXT_CHARS] for t in text]).tocsr()
    idx, sim = neighbours(x, df["date"].dt.tz_convert(None).to_numpy())  # UTC, as naive datetime64
    sig = [signals(t) for t in text]
    words = df["body"].str.count(_WORD).to_numpy()
    skip = reports(df) | newsletters(df) | (words < MIN_WORDS)
    analyse, vocab = vec.build_analyzer(), vec.vocabulary_

    def rare(t: str) -> set[str]:
        return {w for w in analyse(t) if w in vocab}

    funnel = Counter()
    rows = []
    for i in range(len(df)):
        for j, s in zip(idx[i], sim[i], strict=True):
            if j < 0:
                continue
            funnel["neighbour pairs"] += 1
            if skip[i] or words[j] < MIN_WORDS:
                continue
            funnel["later message not a newsletter, report or short; earlier not short"] += 1
            cues, changed = compare(sig[j], sig[i])
            if not cues:
                continue
            funnel["later message uses a new change cue"] += 1
            if s < (MIN_SIM_VALUE if changed else MIN_SIM):
                continue
            funnel["similar enough"] += 1
            at = sorted(p for c in cues for p in sig[i].at[c])
            if at[0] >= CUE_WITHIN:
                continue
            funnel[f"cue within the first {CUE_WITHIN} characters"] += 1
            old = rare(text[j][:TEXT_CHARS])
            shared = max(len(rare(text[i][max(0, p - NEAR) : p + NEAR]) & old) for p in at)
            if shared < MIN_SHARED:
                continue
            funnel["text around the cue shares rare words with the earlier message"] += 1
            rows.append((df["doc_id"].iat[i], group[i], df["doc_id"].iat[j], group[j], round(float(s), 3),
                         cues, changed, _snippet(text[i], at[0])))  # fmt: skip
    pairs = pd.DataFrame(rows, columns=["new_id", "new_group", "old_id", "old_group", "similarity", "cues",
                                        "changed", "new_text"])  # fmt: skip
    pairs = pairs.sort_values("similarity", ascending=False, kind="stable")
    out = (
        pairs.groupby("new_id", sort=False)
        .agg(
            new_group=("new_group", "first"),
            cues=("cues", _union),
            changed_values=("changed", _union),
            new_text=("new_text", "first"),
            hint_ids=("old_id", list),
            hint_groups=("old_group", list),
            hint_similarity=("similarity", list),
        )
        .reset_index()
    )
    # Annotators read from the top: a changed value first, then by the best hint's similarity.
    best = out["hint_similarity"].map(max).to_numpy()
    out = out.iloc[np.lexsort((-best, (out["changed_values"] == "").to_numpy()))].reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    nbrs = pd.DataFrame({
        "doc_id": df["doc_id"].to_numpy(),
        "neighbour_ids": [df["doc_id"].to_numpy()[row[row >= 0]].tolist() for row in idx],
        "similarity": [np.round(s[s > 0], 3).tolist() for s in sim],
    })  # fmt: skip
    return out, dict(funnel), nbrs


def _union(lists: pd.Series) -> str:
    return "|".join(sorted({x for xs in lists for x in xs}))


def build(df: pd.DataFrame, threads: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    df = df.sort_values(["date", "doc_id"]).reset_index(drop=True)
    group = threads.set_index("doc_id").loc[df["doc_id"], "group_id"].to_numpy()
    out, funnel, nbrs = candidates(df, group)
    counts = {
        "messages": len(df),
        "pairs": funnel,
        "announcements": len(out),
        "with_changed_value": int((out["changed_values"] != "").sum()),
        "flagged_groups": int(out["new_group"].nunique()),
        "groups": int(len(set(group))),
        "hints": int(out["hint_ids"].map(len).sum()),
        "hints_in_another_group": int(
            sum(h != g for gs, g in zip(out["hint_groups"], out["new_group"], strict=True) for h in gs)
        ),
        "cues": dict(Counter(c for cs in out["cues"] for c in cs.split("|")).most_common()),
    }
    return out, counts, nbrs


def handcheck(out: pd.DataFrame, df: pd.DataFrame, n: int, path: str, seed: int, exclude: set[str]) -> None:
    """``n`` random announcements (not in ``exclude``) as a checklist; the file stays in data/."""
    rows = df.set_index("doc_id")
    lines = [f"# Hand check of {n} change announcements (seed {seed})", "",
             "1. Does NEW announce a change of a decision, date, amount or plan? 2. Is a HINT the earlier "
             "version it changes?", ""]  # fmt: skip
    pool = out[~out["new_id"].isin(exclude)]
    for k, r in enumerate(pool.sample(n=n, random_state=seed).itertuples(), 1):
        lines += [f"## {k}. rank {r.rank} · cues: {r.cues} · values: {r.changed_values or '-'}", ""]
        shown = [("NEW", r.new_id, 1500)] + [(f"HINT {h + 1}", d, 700) for h, d in enumerate(r.hint_ids[:3])]
        for name, doc, chars in shown:
            m = rows.loc[doc]
            lines += [f"**{name}** {m.date:%Y-%m-%d %H:%M} · {m.sender} · {m.subject} · `{doc}`",
                      "```text", m.body.strip()[:chars], "```", ""]  # fmt: skip
        lines += [
            "- announces a change: [ ] yes [ ] no",
            "- a hint is the earlier version: [ ] yes [ ] no",
            "",
        ]
    Path(path).write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", default="data/interim/clean.parquet")
    ap.add_argument("--threads", default="data/interim/threads.parquet")
    ap.add_argument("--out", default="data/interim/change_candidates.parquet")
    ap.add_argument("--neighbours", default="data/interim/neighbours.parquet", help="also used by #3")
    ap.add_argument("--counts", default="results/enron_stats/change_counts.json")
    ap.add_argument("--handcheck", type=int, default=0, help="write N random announcements to check")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", help="file whose doc_ids the check skips (messages already read)")
    args = ap.parse_args(argv)

    df = pd.read_parquet(args.table, columns=["doc_id", "date", "sender", "to", "cc", "subject", "body"])
    out, counts, nbrs = build(df, pd.read_parquet(args.threads, columns=["doc_id", "group_id"]))
    out.to_parquet(args.out, index=False)
    nbrs.to_parquet(args.neighbours, index=False)
    Path(args.counts).write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.handcheck:
        seen = set(re.findall(r"\b[0-9a-f]{32}\b", Path(args.exclude).read_text())) if args.exclude else set()
        path = f"data/interim/handcheck_changes_{args.handcheck}.md"
        handcheck(out, df, args.handcheck, path, args.seed, seen)
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
