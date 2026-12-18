# Data

All data is real and public; no message or label is generated. Evaluation questions may be drafted with
an LLM and are then verified by an annotator (see "LLM drafts" below). No data file is committed; only
download scripts.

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
  mailboxes. Many kept messages say only "FYI" with the facts in `removed`. Forwarded text without an
  original in the corpus is indexed as extra chunks (see "Chunks"). Limitation in the paper.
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

## Enron: threads and groups

`make threads` (`orgmemory.ingest.threads`) reads `clean.parquet` and writes
`data/interim/threads.parquet` (`parent_id`, `link_rule`, `thread_id`, `group_id` per message);
counts in `results/enron_stats/thread_counts.json`. Rules: docs/ARCHITECTURE.md §3.2.

| | Count |
|---|---:|
| Reply links by quote match | 18,882 |
| … of them to a short parent ("Thanks, will do"; author named in the quote header) | 1,763 |
| Reply links by the subject rule (replies that quote nothing) | 2,005 |
| Quote whose parent is not in the corpus (outside the 30 mailboxes, or dropped) | 31,287 |
| … of them: the same text exists, but under another subject (a daily "Please see attached") | 105 |
| … replies to one such message, put in one thread (721 sets) | 1,549 |
| Quote matching several authors, header names none: no link | 21 |
| Threads / with more than one message | 89,824 / 12,998 |
| Groups / with more than one message | 68,578 / 19,075 |
| Largest thread / group | 22 / 112 messages |

**Hand checks.** Random links; each round checks links the earlier rounds never saw, so a rule is
never scored on the sample that shaped it. Rounds 1–2 were labelled by the team and reviewed with an
AI assistant; rounds 3–5 were labelled by the AI assistant alone (each pair read in full, with a
one-line reason), so a team spot-check of them is still open. The labels are in `data/interim/`
(`handcheck_round*`). Results in issue #2.

| Round | Rule version | Links | Right | Wrong | Can't tell | Right, of decidable (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| 1 (seed 42) | quote | 159 | 159 | 0 | 0 | 100% (97.6–100%) |
| 1 | subject, one direction (5,424 links) | 41 | 23 | 14 | 4 | 62% |
| 2 (seed 7) | subject, both directions (4,401 links) | 40 | 30 | 9 | 1 | 77% (62–87%) |
| 2 | replies joined through an absent parent | 20 | 20 | 0 | 0 | 100% (84–100%) |
| 3 (seed 11) | subject, replies that quote nothing | 30 | 28 | 1 | 1 | 97% (83–99%) |
| 3, after the quote fixes | … the 26 of them still subject links | 26 | 24 | 1 | 1 | 96% (81–99%) |
| 4 (seed 13) | quote links new with the quote fixes | 30 | 30 | 0 | 0 | 100% (89–100%) |
| 5 (seed 23) | quote, final rule, all links | 30 | 30 | 0 | 0 | 100% (89–100%) |
| 5 (seed 41) | subject, final rule | 20 | 18 | 0 | 2 | 100% (82–100%) |
| 5 (seed 41) | replies joined through an absent parent, final | 15 | 15 | 0 | 0 | 100% (80–100%) |

What changed between rounds, and why:

- Round 1: right subject links went back to the parent's sender far more often (19 of 23) than wrong
  ones (5 of 14), so the rule now requires both directions.
- Round 2: most remaining errors (7 of 9) were replies that quote a message, just not one in the
  corpus; the subject rule then picked the latest message it could find. In both rounds such replies
  were wrong far more often (12 of 23 and 7 of 20) than replies that quote nothing (2 of 14 and 2 of
  19 decidable). A reply whose quote names an absent parent is no longer given a subject parent; it
  joins the replies to that same absent message instead.
- Round 3 found quotes that cleaning missed: "---------- Original Text ----------" (12 messages), a
  Lotus Notes header flattened to one line (167) and "X wrote:" / "At 01:29 PM ..., you wrote:"
  attributions (313). Their quoted text stayed in the reply's own text, and the link parser skipped
  them and took a deeper Subject line: 130 quote links pointed past the quoted message to an older
  one (71 now find the right parent; for 59 it is not in the corpus). Cleaning now cuts
  them (after a "wrote:" line followed by `>` lines only that line goes: the author may answer
  between the quoted lines). 115 replies turned out to be copies of another message (the quote had
  hidden that) and were merged; 8 were forwards with no text of their own.
- The same work fixed four gaps in quote matching, each found in the output: a parent with 40–59
  characters of text was never found (its key was shorter than the 60-character lookup); attachment
  markers ("<< File: a.doc >>", "(See attached file: ...)") in a quote broke the match; "you wrote:"
  named nobody, so short parents could not be linked; and a quote's own Subject line was ignored, so
  a daily template linked to an older day's copy. The quote header's subject must now equal the
  parent's (or be its first 15+ characters, when wrapping cut it short). Samples drawn while tuning
  these (45 + 15 links) are not reported as results; round 5 is a fresh sample of the final rules.
- A last pass over the own text found other firms' legal footers ("This e-mail is sent by a law
  firm ... intended recipient", 635 messages) and "Original Message:" markers without dashes (30).
  Both are cut now; 20 random changed messages were read to check that nothing of the author's own
  was cut.

Use of the links:

- **Exact parent** (L1 question→answer pairs, `reply_to` graph edges): quote links only.
- **Thread and group membership**: all rules. A wrong parent inside the same conversation leaves
  the thread right; where it joins two conversations, they share a subject and a participant and so
  sit in one group anyway, so the split is unaffected.

**Groups do not hold the versions of a decision.** For the 30 changed decisions verified during
exploration, all versions share a group in 4 and a thread in 1: an update usually arrives under a
new subject. Linking groups by content similarity chains 40–77% of the corpus into one group, which
cannot be split. So the split keeps these groups, and a separate leakage guard (Splits, below)
removes every message a dev or test question cites, with its content neighbours, from training.
Change candidates and supersedes edges come from content neighbours, not groups: an earlier version
is among the later one's 10 TF-IDF neighbours in 20 of the 30. These 30 decisions guided the design,
so they are not used to evaluate it.

Known limits:

- A person who takes part in many matters with one subject joins them: one group of 52
  "confidentiality agreement" messages spans 1999–2001 through the same legal specialist. Groups
  are larger than necessary, never too small for the split; the cost is a coarser split.
- Forwards count as links (the quoted text is the original), so a thread can hold a forward and the
  discussion that followed it.
- Quotes that are only `>` lines with no header above them are read past (15 links, mostly forwarded
  jokes), and a two-line attribution ("On Wed, 25 Apr 2001, "McGovern, William"" / "<...> wrote:")
  leaves its first line in the own text (16 messages).
- A message whose whole text is a legal footer keeps it: a footer is cut only after the author's own
  text, since a real message can open the same way ("This message is to inform you that your eTicket
  ..."). One of the 20 subject links in round 5 is such a reply.

## Enron: change candidates

`make changes` (`ingest/changes.py`) lists messages that **announce a change** of a decision, date,
amount or plan, for two uses: the flag that stratifies the split, and a reading list for annotators
who write "changed" questions. It writes `data/interim/change_candidates.parquet` and
`results/enron_stats/change_counts.json`. Nothing it outputs becomes a label: annotators confirm every
item and find both versions themselves.

How a message gets on the list:

- Each message's 10 most similar earlier messages within 18 months (TF-IDF on subject and own text)
  are its neighbours: 1,108,534 pairs.
- The later message is skipped if it comes from an outside sender who never receives mail in the
  corpus (newsletters), from a sender who sent the same subject (digits ignored) in 8 or more weeks
  (reports), or if it has fewer than 15 words; the earlier one is skipped below 15 words.
- The later message must use a change cue the earlier one does not ("has been changed", "instead",
  "no longer", "postponed", "rescheduled", "moved to", "pushed back", "delayed", "cancelled",
  "extended", "supersedes", "new date", "correction"). "Revised" is not a cue: it nearly always means
  a new draft of a document.
- Similarity at least 0.3, or 0.2 when a date, dollar amount or percentage next to the cue replaces
  one the earlier message states ("extended to Friday, October 12" after "by Wednesday, October 10").
- The cue sits in the first 1,500 characters (not deep inside a digest or forwarded article) and the
  150 characters around it share at least two rare words with the earlier message.

Result: 3,531 pairs, **1,378 announcements** (356 with a changed value), in **1,273 flagged groups**
of 68,578 (1.9%). The earlier messages of each announcement are kept as hints, most similar first.
Annotators read from the top: announcements with a changed value first, then by similarity.

Hand check (fresh random samples, none of them seen while the rules were set; labelled by the AI
assistant alone, so a team spot-check is still open; labels in `data/interim/handcheck_changes_*`):

| Sample | Announces a change | A hint is the earlier version |
|---|---:|---:|
| 50 random announcements | 31/50 = 62% (95% CI 48–74%) | 8/50 = 16% (8–29%) |
| 30 random announcements with a changed value (top of the list) | 25/30 = 83% (66–93%) | 9/30 = 30% (17–48%) |

How the items were judged (the same rules apply to a spot-check):

- *Announces a change*: yes when a decision, date, time, place, amount, term or plan that was set
  before is now different or cancelled, whether Enron or an outside body (a regulator, an exchange)
  changes it; a request to move one's own meeting counts. No for a question whether something
  changed, a suggestion, a new draft of a document, a news digest, or "nothing has changed".
- *A hint is the earlier version*: yes when a hint states the value or plan that NEW changes, for the
  same event or for the standing schedule it belongs to ("every Thursday at 2:00" before "this
  Thursday's call is cancelled"). Another occurrence of a similar event does not count.
- A spot-check compares with `python -m orgmemory.eval.agreement` (agreement and Cohen's kappa on the
  ticked items; the sheets hold no labels).

What this means:

- The list is a good place to look, not a source of labels. About two in three announcements are real
  changes (meetings cancelled or moved, deadlines extended, trades and counterparties corrected, a
  price cut, a rule replaced); the misses are mostly news digests, forwarded articles and contract
  drafting.
- The hints are weak: the earlier version is among them in about one case in six (one in three at the
  top of the list). Most hints are a similar message about another event (another meeting announced
  by the same assistant). Annotators should search for the earlier version, not trust the hint.
- **Is the earlier version in the corpus at all?** For the 39 real changes whose hints were wrong (both
  samples), earlier mail of the same people within a year was searched with the subject and the text
  around the cue. It found the earlier version for 3 (a meeting to set up, a proposed product
  description, a PRC meeting "scheduled for early August"). For the rest none was found: the first
  notice was sent by someone outside the 30 mailboxes, or the item is a one-off notice. So in the random
  sample 10 of 31 real changes have an earlier version in the corpus (32%, 95% CI 19–50%), and this
  bounds how many "changed" questions can be written, whatever the hint search does. Searching by
  date, time, room or amount next to the cue found no earlier version the neighbours had missed.
- For the split the flag only decides a unit's stratum (Splits, below). A wrong flag adds no label and
  no leakage; it moves a little data from train to test.
- Of the 30 changed decisions verified during exploration, 11 later versions are on the list and 8
  have the right earlier version as a hint. These 30 guided the design, so this is a sanity check,
  not a recall estimate. Most misses are news digests or a change stated without a cue word (a new
  number only).

The rules were set on 95 pairs read while tuning (not reported). An earlier check of 50 random pairs
(before the output was grouped by announcement) gave 26/50 announcing a change and 5/50 with the right
earlier message; it led to the announcement-first output above.

## Splits

Frozen at the *Data foundation* milestone. `make split` (`ingest/split.py`) writes
`splits/enron_groups.csv.gz` (group_id, unit_id, flagged, split), its `.sha256`, the near-duplicate
clusters `data/interim/near_dup_clusters.parquet` (doc_id, cluster_id, size) and
`results/enron_stats/split_counts.json`. Seed 42; two runs give the same checksum.

- **Unit: groups joined by near-duplicates.** A group (threads sharing a non-generic subject and a
  participant) keeps a conversation together, but the same text also reaches other mailboxes, is
  forwarded or re-sent under another subject: 7,412 pairs of messages among the content neighbours
  have cosine ≥ 0.9 with both texts ≥ 30 words (3,713 messages in 1,225 clusters, the largest 74).
  Groups linked by such a pair form one unit: 68,578 groups → 67,327 units, the largest 51 groups. No
  unit, thread or near-duplicate cluster crosses splits (checked after the run).
- **Strata.** A unit is flagged when one of its groups holds a change announcement (1,262 units).
  Flagged units go 30 / 15 / 55 to train / val / test, all other units 80 / 10 / 10, cut by message
  count. Why 30 / 15 / 55 and not the planned 50 / 10 / 40: only about one in three real changes has
  its earlier version in the corpus (above), so the usable pool is about 1,378 × 0.62 × 0.32 ≈ 270
  decisions. Simulated with the uncertainty of both rates, 50 / 10 / 40 reaches the 100 changed test
  questions with probability 0.65 and the 20 dev ones with 0.81; 30 / 15 / 55 gives 0.92 and 0.96, at
  a cost of 247 quote links (1.7%) in train. Training labels do not use the announcements.

| Split | Units | Groups | Messages | Share | Announcements | Quote links |
|---|---:|---:|---:|---:|---:|---:|
| train | 53,049 | 53,950 | 87,153 | 78.1% | 429 | 14,537 |
| val | 6,750 | 6,936 | 11,363 | 10.2% | 188 | 1,911 |
| test | 7,528 | 7,692 | 13,023 | 11.7% | 761 | 2,434 |

- **Leakage guard** (`split.guard`). Units do not hold every version of a decision (a later version
  usually has a new subject), so once the dev and test questions are frozen, every message they cite,
  the threads and groups of those messages, their content neighbours (earlier ones, and later
  messages that list them as a neighbour) and every near copy of all of these are removed from all
  training labels. The number removed is recorded here.

<!-- guard-stats:start -->
- **Leakage guard run result:** `513` cited `doc_id`s expanded to `6,674` guarded messages; **`4,468`** of `87,153` training messages (`5.13%`, covering `3,762` train groups and `4,154` train threads) were removed from all training labels, leaving `82,685` clean training messages (leakage check: `passed`).

| Frozen set | standard | changed | unanswerable | trap | total |
|---|---:|---:|---:|---:|---:|
| dev | 20 | 20 | 10 | 0 | 50 |
| test | 110 | 100 | 40 | 0 | 250 |
| traps | 0 | 0 | 0 | 40 | 40 |
<!-- guard-stats:end -->
- Metrics count a near copy of a gold message as a hit (the near-duplicate clusters), so retrieving
  the copy that sits in another mailbox is not scored as a miss.
- The search index holds all selected messages. Training labels come only from train units; dev
  questions only from val units; test questions only from test units.
- MeetingBank, QMSum: official splits.

## Chunks

`make chunks` (`ingest/chunk.py`, #4) writes `data/interim/chunks.jsonl` (chunk_id, doc_id, text) and
`results/enron_stats/chunk_counts.json`; the pipeline reads it through `corpus.chunks`. A rebuild gives
the same file byte for byte.

- **A chunk is `YYYY-MM-DD | sender | subject` + a newline + a window of text**, at most 256 tokens
  in all, header included, counted with the bge-base tokenizer without special tokens. So the dense
  encoder, the M2 input (≤256 tokens) and the M3 prompt budget see exactly what was counted. Windows
  overlap by 32 tokens and end on a word boundary; window text is a slice of the original text.
- **Own text:** 111,539 messages → 191,815 chunks. 97,677 messages (87.6%) fit in one chunk; every
  chunk is ≤256 tokens (re-counted after the build).
- **Long messages are digests.** 871 messages (0.8%) have 20 or more own chunks and hold 39,267 of
  them (20%); the longest are newsletters and press digests ("Enron Mentions", "Energy Issues",
  "Telecommunications Reports", a law firm's employment alert; up to 302 chunks). They are kept:
  one digest holds many unrelated facts, and chunk-level retrieval is what finds them.
- **Short messages are mostly forwards.** The median own text of a one-chunk message is 34 tokens;
  14,884 messages have under 10 ("FYI", a name). Cleaning (#1) moves quoted and forwarded text to
  `removed`, and for 19,387 messages (17.4%) that text, the real content, has no original in the
  corpus: the announcement or the counterparty's mail came from outside the 30 mailboxes.
- **So forwarded text is indexed** as up to 4 extra chunks `{doc_id}:f{i}` with `| forwarded` at the
  end of the header, when the message has no reply link (#2) and the text has ≥50 words after
  dropping the message's own disclaimer and signature, quote marks, To / Cc / Sent lines, send
  times, address-only lines and other firms' confidentiality notices (From and Subject stay: who
  wrote the original, about what). Text that a corpus message of ≥30 words already holds (TF-IDF
  cosine ≥ 0.9; 3.0% of candidates) is left out: that original is indexed. Result: 24,505 messages,
  **45,897 forwarded chunks**, 237,712 chunks in all.
- Hand check, 30 random forwarded chunks: all are real text of another author whose original is not
  in the corpus (a Reuters story, CAISO refund estimate, a $420,000 letter of credit, meeting
  notices, contract comments; a few personal notes). The first version still carried header lines
  (recipients, send times, `[mailto:...]`, MIME lines); those are now dropped.
- **Copies of one forwarded text** (the same announcement forwarded by several people) join one
  near-duplicate cluster, so the guard removes all of them and metrics count any of them as a hit:
  1,470 pairs. The key is the text without header lines, notice sentences and lines found in more
  than 15 different forwards (letterheads, notices); without that filter, 114 unrelated forwards
  shared one law firm's notice. `near_dup_clusters.parquet` now holds 6,447 messages (3,713 from text
  near-duplicates). The split units and `enron_groups.csv.gz` do not change (same sha256).
- Sanity check on the 12 val draft questions (test drafts not used): BM25 recall@10 is 11/12 with
  and without forwarded chunks. Too few questions to show a gain; it shows no loss. Re-check on the
  frozen dev set; `chunking.forwarded: false` turns it off.
- A message with an empty body is one chunk, its header. A header over 64 tokens (a very long
  subject) is shortened, so every chunk keeps room for its body.

## Graph

`graph/temporal.py` (#17) builds the graph when the pipeline loads (2.7 s on the full corpus): 89,824
threads (12,998 with more than one message, the longest 22) and 3,531 supersedes edges from the change
miner's hints (1,378 of them the top hint of an announcement), weighted by TF-IDF cosine.

- The hints are weak (see *change candidates*: the earlier version is among them in about one case in
  six, one in three at the top). So the expander follows only the top hint, where a wrong edge costs
  one extra candidate for the reranker, and the resolver uses supersedes edges only at or above
  `graph.supersedes_min_cos`, chosen on dev; until then it keeps to the anchor's group.
- Expansion adds readable thread neighbours and top-hint neighbours of the top 10, at most 30, those
  sharing most words with the question. On 200 random top-10 sets it added 7.5 on average (at most 26);
  expansion and resolution together took 0.3 ms at the median and under 1 ms at p95 on a laptop CPU.

### Resolver

On dev, keeping to the anchor's group failed both ways: later "Thanks!" replies and forwards from the
same group became the "current" version, and real versions in another group (a new announcement with
its own subject) never joined the chain. The chain now takes, from the first 20 candidates, messages
linked to the anchor (group, thread, supersedes hint, or a subject with Jaccard >= 0.5 once "RE:",
"FW:", "Updated" and similar prefixes are stripped) whose own text (no header, no forwarded chunks)
holds at least half the anchor's question words. The anchor is the best own-text match among the
first 3 candidates. `supersedes_min_cos` stays null: every value tried lowered the change flag's recall.

Dev, 65 val items (Eldar, Emil, Orxan drafts), calendar planner, BM25 + graph, extractive answerer:

| | TA@1 | Stale@1 | Future@1 | change flag P / R | false refusals | refusal accuracy |
|---|---:|---:|---:|---:|---:|---:|
| group only | 46.2 | 11.5 | 0.0 | 75.0 / 11.5 | 5.7 | 86.2 |
| tuned chain | 57.7 | 3.8 | 0.0 | 100 / 26.9 | 1.9 | 89.2 |

The four settings were picked from a 36-point grid on the same 65 items, so the dev numbers are
optimistic. In the sweep, the neighbouring settings (ratio 0.5 with subject links, pool 10 or 20,
anchor from 1 or 3) gave TA@1 between 57.7 and 61.5. The test set was not used.

### Thresholds

Three cut-offs were left to dev: `resolver.min_rel_score` (drop candidates below a score),
`graph.supersedes_min_cos` (let supersedes hints link versions and confirm a change) and
`answer.abstain_min_score` (answer "not found" below a retrieval score). Swept on the frozen 50 dev
questions (`questions/dev.jsonl`), BM25 + graph + temporal resolver, gold time window:

| setting | TA@1 | Stale@1 | change flag recall | false refusals |
|---|---:|---:|---:|---:|
| all off | 55 | 5 | 30 | 0 |
| `min_rel_score` 5 | 55 | 5 | 30 | 0 |
| `min_rel_score` 10 | 45 | 15 | 30 | 2 |
| `min_rel_score` 15 | 30 | 5 | 15 | 28 |
| `min_rel_score` 20 | 10 | 5 | 0 | 68 |
| `supersedes_min_cos` 0.2 / 0.3 | 55 | 5 | 20 | 0 |
| `supersedes_min_cos` 0.4 / 0.5 | 55 | 5 | 5 | 0 |

No value helps and most hurt. `min_rel_score` is also an absolute score, and the rows of the ablation
score on different scales (BM25 8–36, RRF, M2 logits), so one value cannot mean the same thing in every
row. The abstain gate is in "Abstain gate" below. All three are set to `"off"` in `configs/default.yaml`:
the cut-off is not used, and the ablation's readiness check counts the value as decided (a `null` there
still means "not tuned yet" and blocks the test run). Decided before the test set was run.

## Training labels (L1–L4)

`python -m orgmemory.labels.build_labels --bm25-negatives data/interim/bm25_negatives.jsonl` (#11)
reads the real corpus (`data/interim/messages.jsonl`), the frozen split mapping and
`data/interim/guarded_doc_ids.txt`, then writes `data/labels/l1_*.jsonl`, `l2_*.jsonl`, `l4_*.jsonl`,
`data/interim/handcheck_l1_200.md` and `results/enron_stats/label_counts.json`. Only train and val
labels are built; no test label files are written. `data/raw/qmsum` is not present locally, so L3
(QMSum) has 0 examples.

| Label | train | val |
|---|---:|---:|
| L1 (question->reply) | 3,836 | 493 |
| L2 (single reply) | 3,836 | 493 |
| L3 QMSum | 0 | 0 |
| L4 (time-as-of, with negatives) | 1,912 | 250 |

- `include_requests` fallback is on; L1 + L2 train = 7,672, below the 10,000 brief minimum
  (`clears_10k_brief_minimum: false`). L4 train negatives: 4,576 stale, 1,264 future, 7,544 other;
  val: 250 rows.
- **No leakage verified independently of the builder:** every cited doc in `l1_train`, `l2_train` and
  `l4_train` is in the train split, every doc in `l1_val`, `l2_val` and `l4_val` is in val, and none
  of the 6,674 guarded doc ids appears in any label file (`leakage_checks_passed: true`). File row
  counts match `results/enron_stats/label_counts.json`; there are no `*test*` label files.
- **L1 hand check (200 sampled train pairs, seed 42).** Each pair was checked against the source
  messages in `data/interim/messages.jsonl`. All 400 cited doc ids exist; the reply matches the
  positive message body exactly in 194 pairs and is a contained excerpt in 6 (0 missing). Query
  strings are subject/body extracts: 65/200 do not occur verbatim in the query body (cleaned or
  truncated), which caused ambiguity. Judgments: 132 yes, 51 no, 17 can't tell. Strict precision
  (yes / 200) = **66.0%**; excluding can't tell (yes / (yes + no)) = **72.1%** (132/183).
  No split or guard leakage found.

## M3 training data (L5, L6)

`make l5l6` (#12) downloads QMSum (GitHub, commit `83d7768`) and MeetingBank (HF, revision `5b4fb6f`)
to `data/raw/` with sha256 in `data/raw/meetings_manifest.json`, then writes `data/labels/l5_*.jsonl`,
`l6_*.jsonl` and the counts in `results/meetings/`. Only the official train and validation splits are
used; QMSum and MeetingBank test stay for the summary evaluation. Every example is a chat in the
prompt of `summarize/prompt.py`, the same one M3 gets in the product. A rebuild gives the same files
byte for byte.

**L5 grounded QA (QMSum specific queries).**

| | train | val |
|---|---:|---:|
| queries | 1,095 | 237 |
| dropped: evidence does not fit in 3 chunks | 207 | 45 |
| dropped: too few other chunks | 3 | 0 |
| answered (target with `[n]` citations) | 885 | 192 |
| `NOT_FOUND` | 156 (15.0%) | 34 (15.0%) |
| examples | 1,041 | 226 |

- Sources are transcript chunks built like the e-mail chunks: ≤256 bge tokens with the header
  `meeting | speaker | topic`, one line per turn, annotation marks (`{disfmarker}`, `{vocalsound}`,
  `@ @`) removed. Every source is ≤256 tokens (re-counted).
- Gold: at most 3 chunks overlapping the query's relevant span, the ones covering most of the answer's
  content words, kept only if they cover ≥90% of what the whole span covers and ≥20% of the answer.
  Other sources: the chunks of the same meeting closest to the query, outside the span. Every answer
  sentence cites the gold chunk sharing most of its words. Source order is shuffled.
- QMSum answers paraphrase, so gold covers a median 62% of the answer's content words (val 58%); the
  best other source covers 16%.
- `NOT_FOUND`: the query with the four closest chunks from meetings of another domain (product design /
  academic / committee, from the speaker labels). Another meeting of the same domain could hold the
  answer (many AMI meetings design the same remote control).
- Length with the Qwen2.5 chat template, target included: median 1,146 tokens, p99 1,248, max 1,319,
  within the 2,048-token training window.
- Hand check, 20 random val examples (source openings) and 5 in full: the gold chunks hold the answer's
  content in all 5 full reads; 2 of their 18 sentences cite a weaker chunk than the best one. Some
  QMSum answers name the wrong speaker; they are kept as written.

**L6 summaries (MeetingBank agenda items).**

| | train | validation |
|---|---:|---:|
| items | 5,169 | 861 |
| dropped: prompt > 1,700 or summary > 300 Qwen tokens | 2,275 | 337 |
| dropped: summary not supported by the transcript | 2,255 | 395 |
| examples | 639 | 129 |

- MeetingBank summaries are the agenda text, written before the meeting: many hold contract numbers,
  dates or file ids the transcript never says, and some segments are cut from a different item.
  Training on them teaches the answerer to add facts. An item is kept only if its transcript holds
  ≥70% of the summary's content words and every number in it. That leaves 639 train examples, about
  0.7 × L5; the M3 mix decides how much L6 to use (#18).
- Full sequence median 685 Qwen tokens, max 1,767; summary median 32 words.
- MeetingBank's splits are by agenda item, not by meeting: 535 meetings have items in both train and
  validation, 529 in train and test. The summary evaluation on MeetingBank test reports this.

### M3 on the Enron dev questions

The seed-42 adapter answered the 65 dev items behind the tuned pipeline (calendar planner, BM25,
graph, temporal resolver); generation ran once on the Academy GPU (bf16, greedy, 150 new tokens).
The first run showed a leak in time: for as-of questions the prompt also held the current version,
and on 9 answers the model cited a message dated after the question's date (5 of them on "nothing
decided yet" items). The answerer now shows only sources dated within the window for as-of
questions; a later change still reaches the user through the change flag and the timeline.

| answerer | cites a later message | refuses unanswerable | false refusals | answerable citing gold | TA@1 |
|---|---:|---:|---:|---:|---:|
| extractive (first sentence of [1]) | 0 | 50.0% | 1.9% | 31 / 53 | 57.7 |
| M3, first run | 9 | 41.7% | 17.0% | 25 / 53 | 38.5 |
| M3, window-limited sources | 0 | 83.3% | 15.1% | 28 / 53 | 46.2 |

Every answerable item M3 refused in the first run was one where the resolver's version was not the
gold one, so the sources it saw did not hold the answer: the remaining false refusals are retrieval
and resolver errors that M3 declines to paper over. Dev numbers, one seed; the test set was not used.

**All three seeds** (same 65 dev items, window-limited sources, prompts identical across seeds):

| seed | cites a later message | refuses unanswerable | false refusals | refusal accuracy | answerable citing gold | TA@1 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0 | 83.3% | 15.1% | 84.6% | 52.8% | 46.2 |
| 13 | 0 | 91.7% | 43.4% | 63.1% | 35.8% | 38.5 |
| 2026 | 0 | 83.3% | 13.2% | 86.2% | 50.9% | 50.0 |
| mean ± sd | 0 | 86.1 ± 4.8% | 23.9 ± 16.9% | 78.0 ± 12.9% | 46.5 ± 9.3% | 44.9 ± 5.9 |

Seed 13 refuses far more often; it was also the most cautious seed on L5 val (false refusals 0.109
against 0.042 and 0.031), so the spread comes from training, not from these 65 items. No seed cites a
message dated after an as-of question's window. The deployed GGUF is seed 42.

**Quantised M3 (#22).** The seed-42 adapter merged into the base model, converted to GGUF and
quantised to Q4_K_M with llama.cpp (build b13335): 2,950 MB in f16, 940 MB quantised (sha256
`4fb8fc16…d019f0`). Served by `llama-server` on a laptop CPU and scored on the same 226 L5 val examples
(`eval_m3 --server`), against the bf16 adapter on the GPU:

| seed 42, L5 val | false refusals | refusal precision / recall | citation precision | supported | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| bf16 (GPU) | 0.042 | 0.790 / 0.882 | 0.871 | 0.775 | 0.225 |
| GGUF Q4_K_M (CPU) | 0.010 | 0.931 / 0.794 | 0.805 | 0.945 | 0.234 |

Quantisation keeps the quality but shifts the behaviour: the Q4 model refuses less (3 fewer of the 34
`NOT_FOUND` examples refused), and its citations are less often the gold chunk (−6.6 points), while
more of its sentences pass citation alignment. One seed, one run each.

**Abstain gate.** `answer.abstain_min_score` answers "not found" without calling M3 when the best
retrieval score is below it. On the same 65 dev items the BM25 top-1 score does not separate the
unanswerable items (7.9–24.3) from the answerable ones (8.6–36.0), so every threshold only adds
false refusals:

| `abstain_min_score` | refuses unanswerable | false refusals | refusal accuracy |
|---|---:|---:|---:|
| null (or ≤ 8) | 83.3% | 15.1% | 84.6% |
| 12 | 83.3% | 20.8% | 80.0% |
| 16 | 91.7% | 41.5% | 64.6% |
| 20 | 100% | 69.8% | 43.1% |

It stays null: refusals come from M3 itself (`NOT_FOUND`), from citation alignment and from the
in-window source filter, not from a retrieval-score cut-off.

## Question sets

Frozen at the *Evaluation sets* milestone. Written by the team before any model is trained, without
looking at system outputs.

| Set | Written from | standard | changed | unanswerable | total |
|---|---|---:|---:|---:|---:|
| dev | val units | 20 | 20 | 10 | 50 |
| test | test units | 110 | 100 | 40 | 250 |

- Dev is for every threshold and model choice. The test set is run once, for the final numbers.
- Each item (`orgmemory.schemas.EvalItem`): question (English), time window, intent
  (as_of / current / history), **every version of the decision with its doc_id and date**, supporting
  doc_ids. The gold answer, the stale versions and the not-yet-decided versions are derived from
  these, never typed by hand.
- Unanswerable: topics absent from the corpus, and as-of questions dated before the first version.
- "Changed" candidates come from the change-announcement list (Enron: change candidates, above). The
  script only proposes; annotators confirm the change and find the earlier version.
- LLM drafts: an item may be drafted with an LLM from the source messages. It is marked `llm-drafted` in
  `notes` and enters a frozen set only after an annotator has checked its question, versions and dates
  (docs/ANNOTATION.md §2, rule 3). LLM-drafted items: dev 11, test 51, traps 10 (total 72 / 340).
- Agreement: two annotators label the same 60 items independently (changed yes/no, gold doc_id);
  Cohen's kappa for "changed", exact agreement for the gold doc_id.

## Privacy

Real people's mail: names are replaced by aliases in the demo and the paper; personal folders are
not used.
