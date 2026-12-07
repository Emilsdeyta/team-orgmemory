"""Draw the random cleaned messages for the hand check of issue #1 and write them as a checklist.

    python scripts/sample_handcheck.py [--table data/interim/clean.parquet] [--n 20] [--seed 42]
        [--out data/interim/handcheck_20.md]

The sample is fixed by the seed: anyone who builds data/interim/clean.parquet with `make interim`
gets the same messages. Each entry shows the kept text and what cleaning removed; the reader marks
whether quoted or forwarded text, a disclaimer or a signature was left in, or own text was removed.
The output stays in data/ (real mail is not committed); only the result of the check goes into the issue.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/interim/clean.parquet")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/interim/handcheck_20.md")
    args = ap.parse_args()

    columns = ["doc_id", "date", "sender", "subject", "body", "removed", "mailboxes"]
    df = pd.read_parquet(args.table, columns=columns)
    sample = df.sort_values("doc_id").sample(n=args.n, random_state=args.seed)
    out = [
        f"# Hand check of the cleaned Enron mail ({args.n} messages, seed {args.seed})",
        "",
        "For each message, tick what is wrong (or nothing) and add a note.",
        "",
        "- [ ] quoted or forwarded text left in KEPT",
        "- [ ] disclaimer or signature block left in KEPT",
        "- [ ] the author's own text is in REMOVED",
        "",
    ]
    for i, r in enumerate(sample.itertuples(), 1):
        out += [
            "---",
            "",
            f"## {i}. `{r.doc_id}`",
            "",
            f"{r.date:%Y-%m-%d %H:%M} UTC · {r.sender} · mailboxes: {', '.join(r.mailboxes)}",
            f"Subject: {r.subject}",
            "",
            "KEPT:",
            "```text",
            r.body.strip(),
            "```",
            "",
            "REMOVED:",
            "```text",
            (r.removed or "").strip()[:3000] or "(nothing)",
            "```",
            "",
            "- [ ] quote left  - [ ] disclaimer/signature left  - [ ] own text removed  - [ ] OK",
            "- Note:",
            "",
        ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(out), encoding="utf-8")
    print(f"{args.n} messages -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
