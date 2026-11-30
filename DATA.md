# Data

All data is real and public. Nothing is generated. No data file is committed; only download scripts.

## Sources

| Dataset | Version / access | Licence | Used for |
|---|---|---|---|
| Enron e-mail (CMU, CALO project) | May 7, 2015 version, `enron_mail_20150507.tar.gz` from https://www.cs.cmu.edu/~enron/ (or the Kaggle CSV mirror with `file`, `message` columns) | Released by FERC; distributed by CMU for research | retrieval, graph, temporal labels, test set |
| MeetingBank | `load_dataset("huuuyeah/meetingbank")` | CC BY-NC-SA 4.0 | M3 training, second domain |
| QMSum | https://github.com/Yale-LILY/QMSum | MIT | evaluation with real queries |

Not used: ICSI on its own (its meetings are already part of QMSum); EmailSum (licence of the
underlying data unclear). Enron and MeetingBank are separate tenants with separate indexes: they are
different organisations.

Archive SHA-256: recorded with the first `make data` (issue #1).

## Enron: known issues

- **No thread headers.** The CMU corpus has no In-Reply-To / References headers, so threads are
  rebuilt: first by matching a reply's quoted text ("-----Original Message-----") to the start of an
  earlier message, then by normalised subject (RE:/FW: stripped) + sender among the parent's
  recipients + date order (docs/ARCHITECTURE.md §3.2). This follows Klimt & Yang (2004) and the Enron
  Threads Corpus (Jamison & Gurevych, RANLP 2013). The rule and its hand-checked precision (200 links)
  go in the paper.
- **Duplicate copies.** The same message sits in several folders (`_sent_mail`, `sent`,
  `all_documents`, ...) and in the recipients' mailboxes. Deduplicated by a hash of sender, date,
  subject and body; that hash is the message's `doc_id`.
- **File names end with a dot** (`allen-p/_sent_mail/1.`). Windows drops the dot on extraction, the
  Kaggle CSV keeps it. Paths are normalised without it and used for display only; labels, splits,
  indexes and the test set use `doc_id`.
- **Forged senders.** CMU notes that some "From" fields are forged. Limitation in the paper.
- **Broken dates.** Some Date headers fall outside 1997–2002; counted in `date_outliers` and dropped
  from temporal labels.
- No attachments; some messages were deleted at employees' request.

## Enron: mailbox selection

`make stats` ranks mailboxes by unique messages in their own sent folders and keeps the top 30
(`results/enron_stats/top_users.md`, `selected_users.txt`): from dasovich-j (5,366 sent) to
watson-k (971 sent).

## Enron: corpus audit

`scripts/audit_enron.py` checks the architecture's assumptions; the full output is in
`results/enron_stats/audit.json`. These numbers come from the Hugging Face mirror of the same 517,401
files (`dpdl-benchmark/enron-maildir`, `raw` column); the CMU archive is the reference source and is
checked against them in issue #1. The heuristics are rough: they size the data, they are not the
pipeline.

| | Count |
|---|---:|
| Files / unique messages / mailboxes | 517,401 / 254,372 / 150 |
| Duplicate copies removed | 263,029 |
| Dates outside 1997–2002 | 371 |
| **Selected 30 mailboxes: unique messages** | **136,702** |
| … per year, 1999 / 2000 / 2001 / 2002 | 4,394 / 47,985 / 75,127 / 8,798 |
| … tokens of own text (quotes removed) | 20.1 M |
| … with a quoted block | 64,694 (47%) |
| Reply links by quote match / by subject rule only | 17,623 / 10,429 |
| Subject rule agrees with quote match, where both apply | 6,978 of 8,447 (83%) |
| Question→reply pair candidates (L1) | 5,605 |
| Non-generic subject groups / spanning ≥2 days / ≥7 days | 67,879 / 13,570 / 5,844 |
| "Decision changed" candidate groups: change cue / changed amount / either | 901 / 360 / 1,179 |

What this changes:

- **L1 is smaller than hoped** (~5.6k pairs before the split). L2 (subject→body) and L3 carry the
  volume for M1; L1 can be widened with request sentences ("please send", "could you").
- **"Changed" cases are scarce and noisy**: about 1,200 candidate groups, many of them recurring
  reports. A plain 10% test share would leave about 120 candidates for 100 changed test questions,
  so the split is stratified by the candidate flag (below).
- **Quote matching is viable**: 47% of messages quote something, and the subject rule agrees with
  the quote match in 83% of the cases where both apply.

## Splits

Frozen at the *Data foundation* milestone.

- Enron: by reconstructed **group** (threads that share a non-generic normalised subject), seed 42.
  A decision and its later revision often sit in different threads with the same subject; splitting
  by thread could put one version in train and the other in test.
- Stratified by the change-candidate flag (issue #9), computed before the split from unlabelled
  text: candidate groups 50 / 10 / 40, all other groups 80 / 10 / 10 (train / val / test). This gives
  the test set enough "changed" cases without leakage; the paper reports the smaller share of
  candidate groups in train.
- `splits/enron_groups.csv.gz` (group_id → split) and its checksum are committed.
- The search index holds all selected messages. Training labels come only from train groups; dev
  questions only from val groups; test questions only from test groups.
- MeetingBank, QMSum: official splits.
- Split sizes (groups, messages, labelled pairs per set) are recorded here when the split is frozen.

## Question sets

Frozen at the *Evaluation sets* milestone. Written by the team before any model is trained, without
looking at system outputs.

| Set | Written from | standard | changed | unanswerable | total |
|---|---|---:|---:|---:|---:|
| dev | val groups | 20 | 20 | 10 | 50 |
| test | test groups | 110 | 100 | 40 | 250 |

- Dev is for every threshold and model choice. The test set is run once, for the final numbers.
- Each item (`orgmemory.schemas.EvalItem`): question (English), time window, intent
  (as_of / current / history), **every version of the decision with its doc_id and date**, supporting
  doc_ids. The gold answer, the stale versions and the not-yet-decided versions are derived from
  these, never typed by hand.
- Unanswerable: topics absent from the corpus, and as-of questions dated before the first version.
- "Changed" candidates come from a mining script (same-group pairs where the later message has change
  cues or a different amount/date). The script only proposes; annotators verify and write the
  question in their own words.
- Agreement: two annotators label the same 60 items independently (changed yes/no, gold doc_id);
  Cohen's kappa for "changed", exact agreement for the gold doc_id.

## Privacy

Real people's mail: names are replaced by aliases in the demo and the paper; personal folders are
not used.
