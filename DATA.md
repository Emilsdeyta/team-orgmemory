# Data

All data is real and public. Nothing is generated. No data file is committed; only download scripts.

## Sources

| Dataset | Version / access | Licence | Used for |
|---|---|---|---|
| Enron e-mail (CMU, CALO project) | May 7, 2015 version, `enron_mail_20150507.tar.gz` from https://www.cs.cmu.edu/~enron/ (or the Kaggle CSV mirror with `file`, `message` columns) | Released by FERC; distributed by CMU for research | retrieval, graph, temporal labels, test set |
| MeetingBank | `load_dataset("huuuyeah/meetingbank")` | CC BY-NC-SA 4.0 | M3 training, second domain |
| QMSum | https://github.com/Yale-LILY/QMSum | MIT | evaluation with real queries |

Archive SHA-256 (fill in after `make data`): `...`

## Enron: known issues

- **No thread headers.** The CMU corpus has no In-Reply-To / References headers, so threads are
  rebuilt: normalised subject (RE:/FW: stripped) + shared participants + date order + quoted text
  ("-----Original Message-----"). This follows Klimt & Yang (2004) and the Enron Threads Corpus
  (Jamison & Gurevych, RANLP 2013). The thread-building rule and its checked precision go in the paper.
- **Duplicate copies.** The same message sits in several folders (`_sent_mail`, `sent`,
  `all_documents`, ...) and in the recipients' mailboxes. Deduplicated by a hash of sender, date,
  subject and body.
- **Forged senders.** CMU notes that some "From" fields are forged. Limitation in the paper.
- **Broken dates.** Some Date headers fall outside 1997–2002; counted in `date_outliers` and dropped
  from temporal labels.
- No attachments; some messages were deleted at employees' request.

## Enron: mailbox selection

`make stats` ranks mailboxes by unique messages in their own sent folders and keeps the top 30.
Output: `results/enron_stats/`. Paste `top_users.md` below.

<!-- paste results/enron_stats/top_users.md here -->

## Splits

- Enron: by reconstructed **thread**, 80 / 10 / 10, fixed seed. Test questions are written only from
  test threads.
- MeetingBank, QMSum: official splits.
- Split sizes: fill in.

## Test set (frozen 5 Dec)

300 questions written by the team from Enron test threads; 100 of them "the decision changed later".
Each question has its gold source(s) and the date it refers to. Every question is checked by a second
person; agreement reported as Cohen's kappa. After freezing, the test set is used once, for the final
numbers.

## Privacy

Real people's mail: names are replaced by aliases in the demo and the paper; personal folders are
not used.
