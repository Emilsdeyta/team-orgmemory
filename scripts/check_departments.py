"""Check the mailbox -> department evidence against the cleaned corpus and count messages per department.

    python scripts/check_departments.py [--table data/interim/clean.parquet]
        [--evidence results/enron_stats/departments.json] [--org configs/org.yaml]

A mapping passes when every quote appears verbatim (whitespace and case folded) in the subject, own
text or removed text of its doc_id (or of the message that doc_id was merged into), the quotes come
from at least two different messages, and at least one is a strong kind: the owner's signature, the
owner's own statement, or an organisational announcement. The department in the evidence file must
match configs/org.yaml. Exit code 1 if any mapping fails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter

import pandas as pd
import yaml

STRONG = {"signature", "self", "announcement"}
_WS = re.compile(r"\s+")


def norm(s: str | None) -> str:
    return _WS.sub(" ", s or "").strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/interim/clean.parquet")
    ap.add_argument("--evidence", default="results/enron_stats/departments.json")
    ap.add_argument("--org", default="configs/org.yaml")
    args = ap.parse_args()

    df = pd.read_parquet(args.table, columns=["doc_id", "subject", "body", "removed", "mailboxes", "aliases"])
    text = {r.doc_id: " || ".join(map(norm, (r.subject, r.body, r.removed))) for r in df.itertuples()}
    merged_into = {a: r.doc_id for r in df.itertuples() for a in r.aliases}
    org = yaml.safe_load(open(args.org, encoding="utf-8"))["departments"]
    evidence = json.load(open(args.evidence, encoding="utf-8"))

    failed = 0
    for user in sorted(org.keys() | evidence.keys()):
        e = evidence.get(user, {})
        problems, docs, kinds = [], set(), set()
        if e.get("department") != org.get(user):
            problems.append(f"department {e.get('department')!r} != org.yaml {org.get(user)!r}")
        for item in e.get("evidence", []):
            doc = item["doc_id"] if item["doc_id"] in text else merged_into.get(item["doc_id"])
            if doc is None:
                problems.append(f"{item['doc_id'][:8]} not in table")
            elif norm(item["quote"]) not in text[doc]:
                problems.append(f"quote not in {item['doc_id'][:8]}")
            else:
                docs.add(doc)
                kinds.add(item.get("kind"))
        if len(docs) < 2:
            problems.append(f"{len(docs)} message(s)")
        if not kinds & STRONG:
            problems.append("no signature/self/announcement quote")
        failed += bool(problems)
        status = "FAIL" if problems else "ok  "
        print(f"{status} {user:14s} {org.get(user, '-'):26s} messages={len(docs)} {problems}")

    per_dept: Counter[str] = Counter()
    in_two = 0
    for boxes in df.mailboxes:
        depts = {org[b] for b in boxes if b in org}
        per_dept.update(depts)
        in_two += len(depts) > 1
    mailboxes = Counter(org.values())
    print(f"\n{'department':26s} mailboxes messages share")
    for d, n in per_dept.most_common():
        print(f"{d:26s} {mailboxes[d]:9d} {n:8,d} {n / len(df):6.1%}")
    print(f"messages {len(df):,}; in two or more departments {in_two:,}")
    print(f"\n{len(org) - failed}/{len(org)} mappings pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
