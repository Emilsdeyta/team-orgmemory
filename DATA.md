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

Archive SHA-256 (`enron_mail_20150507.tar.gz`, 443,254,787 bytes):
`b3da1b3fe0369ec3140bb4fbce94702c33b7da810ec15d718b3fadf5cd748ca7`.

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

## Enron: cleaning

`make interim` (`orgmemory.ingest.build_clean`) reads the CMU archive for the 30 selected mailboxes,
deduplicates by `doc_id`, cleans each message (`orgmemory.ingest.clean`) and writes
`data/interim/clean.parquet`. Counts: `results/enron_stats/clean_counts.json`; owner addresses with
their evidence: `results/enron_stats/owner_addresses.json`. The unique message count matches the
audit on the mirror (136,702), so the mirror and the CMU archive agree.

Cleaning keeps the author's own text. It removes, in order: undeclared quoted-printable encoding
(decoded), quoted replies and forwarded blocks (Outlook and Lotus Notes headers in their 12-hour,
24-hour, one-line and column layouts, "Original Text" and "X wrote:" attributions, raw MIME headers,
`>` lines), the Enron legal disclaimer and other firms' legal footers (only near the end of the
text: a "PRIVILEGED AND CONFIDENTIAL" heading opens real legal memos), and a
trailing contact block of at most 8 lines (phone, address, e-mail, attachment names, BlackBerry
footer). A memo's own "To: All Employees / From: Office of the Chairman" lines are kept: a reply
header always carries an address, a time or a Sent line, a memo header does not. The sign-off name
is kept; a message made only of contact-like text is kept whole. Everything removed is stored in
the `removed` column: thread linking (#2) matches a reply's quoted text against its parent's own text.

| | Count |
|---|---:|
| Files read (30 mailboxes) | 295,419 |
| Duplicate copies removed (same `doc_id`) | 158,717 |
| Unique messages | 136,702 |
| Dropped: only in the shared `scott-s` folders (see below) | 376 |
| Dropped: not e-mail (`calendar`, `contacts`, `tasks` folders) | 5,195 |
| Dropped: private or personnel folder (see below) | 1,821 |
| Dropped: date outside 1997–2002 | 162 |
| Dropped: more than 50 recipients | 2,730 |
| Dropped: auto-notification (out of office, bounces, Outlook synchronization logs, ...) | 2,587 |
| Dropped: empty after cleaning | 9,855 |
| Merged: copies of one text (time-zone-shifted date, or sent to several lists) | 2,437 |
| **Kept** | **111,539** |
| … with removed text (quote, disclaimer or signature) | 65,238 |

The kept corpus holds 14.1 M words of own text (whitespace-split; median 31 per message), dated
1997-01-01 to 2002-06-25. Per year: 1997–1999 3,726; 2000 38,820; 2001 61,359; 2002 7,634. All
figures are in `clean_counts.json`.

Rules are checked in the order of the table; a message counts under the first rule it fails. Every
rule has unit tests (`tests/test_clean.py`), and every rule added after the first version was
prompted by a problem found in random samples of the real output.

**Excluded folders.** A message in any of these folders is dropped, even if it also sits in another
folder: its owner filed it as such.

- Not e-mail: `calendar` (an entry's date is the meeting time, not a sending time: it would look
  like mail from the future), `contacts` (address-book cards), `tasks`.
- Private or personnel: `personal`, `personal_addresses`, `private_folders`, `passwords`,
  `brokerage_accounts`, `humor`, `funny`, `fun_emails`, `junk_mail`, `cousins`, `girls`, `boat`,
  `mehpictures`, `resume`, `resumes`, `resumes_for_recruiting`, `prc`, `performance_management`,
  `evaluation`, `compensation`, `compensation_and_benefits`, `hr_data`, `personnel_issues`,
  `time_off`. Candidates' CVs, performance reviews and pay are other people's personal data; the
  system answers organisational questions, not questions about individuals.

**A shared mailbox.** Two people used `susan.scott@enron.com`. In `scott-s`, the 1999–2000 Lotus
Notes folders (`_sent_mail`, `all_documents`, `discussion_threads`, `notes_inbox`) mix an ENA
trader's mail with a pipeline lawyer's privileged mail, and a message cannot be assigned to one of
them; the 2001–2002 Outlook folders hold the trader's mail only. Copies in the four Notes folders are
ignored (4,864 files); 376 messages that no other folder holds leave the corpus. `scott-s` keeps
2,524 messages. The rule is `SHARED_FOLDERS` in `build_clean.py`.

**Copies of one text.** `doc_id` hashes the date, so two kinds of copies survive it: the same Date
header read in another time zone (17:26, 22:26 and 03:26 UTC for one message), and one announcement
sent minutes apart to several distribution lists. Left in, one text looks like several versions of a
decision (the error this project measures) and a question about it has several correct answers.
Same sender, subject and own text, each copy within 26 hours of the previous one, are merged: the
sent-folder copy is kept, recipients are united (each of them received this exact text) and the other
ids are stored in `aliases`, so a label on any copy still resolves. The same text more than 26 hours
later (a weekly reminder) stays a separate message.

**Owner addresses.** One person can appear under several addresses: `vince.kaminski@`,
`j.kaminski@` and `kaminski@`; `mark.taylor@`, `.taylor@` (a truncated form) and `e.taylor@`. Access
rules match people by address, so every variant must map to one person. The evidence is each
owner's own sent folders: an address counts as the owner's when it sent at least 5 of those messages
and carries the owner's last name; assistants who send on the owner's behalf (`patti.thompson@` in
`beck-s`) are other people and keep their address. 12 variants of 30 owners are rewritten to the
most frequent `first.last@` form; the counts behind each one are in `owner_addresses.json`.

Known limits:

- **Forward-only messages are dropped.** Almost all "empty after cleaning" messages are forwards
  without a comment; the forwarded text has another author. Some of it is useful (a forwarded
  company announcement); its original is in the corpus only if it was sent from or to one of the 30
  mailboxes. Many kept messages say only "FYI" with the facts in `removed`. Whether forwarded text is
  indexed is decided with retrieval (#5), not here. Limitation in the paper.
- **Addresses of people outside the 30 mailboxes are not merged** (`calger@` and
  `christopher.calger@`): there is no sent folder to prove they are one person.
- **News digests and newsletters stay in.** "Enron Mentions" press digests (up to 218k characters),
  pipeline notices and external newsletters are real mail the employees received; they dominate
  keyword counts and some facts exist only there. They are not company statements; question writers
  cite an internal message where one exists.
- **No attachments.** Deal sheets, budgets and contracts are often only referred to ("see attached").
- **Notes to-do items** (a few dozen, e.g. "Call Alan Comnes" with no recipients) remain.
- **Encoding damage in the source.** Non-breaking spaces became `?` in some messages
  ("financing.?"); left as is, the meaning is intact.
- Hand check: before the split is frozen, a second member reads 20 random cleaned messages and
  records any quoted text left (issue #1).

## Enron: departments

Access rules need a department for every mailbox (docs/ARCHITECTURE.md §4.1). The corpus has no
org chart, so each mapping in `configs/org.yaml` comes from the mail itself. The evidence is in
`results/enron_stats/departments.json`: title, business unit, confidence, role changes, and 5–8
verbatim quotes with their doc_ids. A mapping needs quotes from at least two different messages, and
at least one must be the owner's signature, the owner's own statement about their role, or an
organisational announcement. `python scripts/check_departments.py` checks every quote against
`clean.parquet` and prints the counts below; all 30 mappings pass.

| Department | Mailboxes | Messages | Share |
|---|---:|---:|---:|
| `legal` | 11 | 49,149 | 44.1% |
| `trading` | 7 | 18,698 | 16.8% |
| `government_affairs` | 2 | 15,816 | 14.2% |
| `risk_operations_research` | 4 | 14,855 | 13.3% |
| `executive` | 4 | 10,074 | 9.0% |
| `pipelines` | 2 | 4,024 | 3.6% |

A message belongs to a department when one of its mailboxes does; 926 messages sit in mailboxes of
two departments and count in both.

Choices that are ours, not Enron's:

- **Six departments.** A department of one mailbox would make its head's view the same as one
  employee's. Research (`kaminski-v`) is grouped with risk management and energy operations
  (`beck-s`, `love-p`, `giron-d`); gas and power trading, including deal control (`symes-k`), form
  one `trading` department.
- **The pipeline lawyer is in `pipelines`.** `fossum-d` is General Counsel of ETS, the pipeline
  unit (Northern Natural Gas, Transwestern); the department follows the business unit, as for
  `watson-k`.
- **`executive`** holds the chief executive and operating officers of the business units (Enron
  Americas: `lavorato-j`, `kitchen-l`; Enron Global Markets: `shankman-j`) and the corporate chief
  of staff (`kean-s`).
- **`scott-s` is `trading`** for its 2001–2002 mail only (see "A shared mailbox" above).

Limits:

- **One department per mailbox for the whole period.** People moved: `bass-e` from risk management
  to trading in 2000, `dorland-c` from Calgary to Houston and back, `love-p` to UBS in 2002. Each
  move is recorded with its quote under `changes`; access does not model it.
- **Letterhead is weak evidence.** For `shackleton-s` the only strong quotes are letterhead lines
  ("Enron Wholesale Services 1400 Smith Street, EB3801a"); the department rests on four colleagues'
  statements ("another ECT Legal Atty.", "from the ENA legal dept. financial trading group").
- The mix is uneven: legal is 44% of the corpus, pipelines 4%. Questions are written in equal numbers
  per department so that the scores do not mostly measure legal mail.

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
