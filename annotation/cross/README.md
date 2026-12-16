# Cross-annotation packages (#10)

Blind 15-item packages for the κ overlap (docs/ANNOTATION.md §6). They live outside `questions/`
because the CI validator reads every JSONL there and blind rows have no qtype. A package holds only
`qid`, `split`, `question`, `window` and `intent`: no qtype, versions or notes.

| Package | Items from | Labelled by | Labels file |
|---|---|---|---|
| `emil_blind_15.jsonl` / `.md` | `annotation/drafts/emil.jsonl` (7 standard, 5 changed, 3 unanswerable) | Eldar | `eldar_labels_15.jsonl` |
| `eldar_blind_15.jsonl` / `.md` | `annotation/drafts/eldar.jsonl` | **a language model, not a person** | `model_labels_15.jsonl` |

**`model_labels_15.jsonl` holds model labels, not human labels.** A language model set them from the blind
package, `docs/ANNOTATION.md` and the corpus, without access to the author's draft file. Every row says so
(`author: "model"` and the start of `notes`). Agreement with them is model-human agreement: report it on its
own, never as the human κ and never pooled with Eldar's labels (docs/ANNOTATION.md §2 rule 3 and §6 ask for
people). The human label of this package by Orxan does not exist.

How to label: search the corpus from scratch for each item. Do not open the author's draft
file for these qids. Write one EvalItem per line (format in docs/ANNOTATION.md) with your
`qtype`, `versions` and `support_ids`, keeping `qid`, `split`, `question`, `window` and `intent`.

Score:

```bash
python -m orgmemory.labels.cross_annotate score --ref annotation/drafts/emil.jsonl \
    --second annotation/cross/eldar_labels_15.jsonl --splits splits/enron_groups.csv.gz \
    --messages data/interim/messages.jsonl
```

The package was made with
`python -m orgmemory.labels.cross_annotate prepare --input annotation/drafts/emil.jsonl --blind-out annotation/cross/emil_blind_15.jsonl --sheet-out annotation/cross/emil_blind_15.md`
(seed 42; trap items are skipped).
