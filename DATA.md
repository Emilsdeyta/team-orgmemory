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

Archive SHA-256 (fill in after `make data`): `...`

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

`make stats` ranks mailboxes by unique messages in their own sent folders and keeps the top 30.
Output: `results/enron_stats/`. Paste `top_users.md` below.

<!-- paste results/enron_stats/top_users.md here -->

## Splits

Frozen at the *Data foundation* milestone.


- Enron: by reconstructed **group** (threads that share a non-generic normalised subject), 80 / 10 /
  10, seed 42. A decision and its later revision often sit in different threads with the same
  subject; splitting by thread could put one version in train and the other in test.
  `splits/enron_groups.csv.gz` (group_id → split) and its checksum are committed.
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
