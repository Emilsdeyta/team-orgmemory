# OrgMemory architecture

Version 1.1. The source of truth for the system design: data contracts, offline and online
pipelines, models, evaluation protocol and deployment. Section 12 records each design decision and
the alternative it replaces. Module owners in brackets: [Data], [Retrieval], [Graph+Summary],
[Product].

## 0. Design principles

1. **Time is part of the query plan, not only a ranking feature.** Every question gets a reference
   window, every item a date, and choosing "the version valid then" is an explicit, inspectable step.
2. **Learn what needs learning, compute what is arithmetic.** Relevance is learned. "The latest
   relevant version on or before the window end" is a rule over learned scores. Every learned
   component has a rule or zero-shot counterpart in the ablation.
3. **Stage 1 retrieves all versions; stage 2 chooses one.** The retriever is never trained to push
   away other versions of the same topic: they are exactly what the reranker and resolver need.
4. **One pipeline, two callers.** The API and the evaluation harness build the same `Pipeline` from
   the same config. The paper reports the deployed (int8 / Q4) system next to full precision.
5. **Stable IDs, frozen splits, no tuning on test.** Everything is keyed by `doc_id`; splits and
   question sets are frozen files; every threshold is tuned on dev.
6. **Independent components.** The graph uses a frozen encoder and M2's negatives come from the
   zero-shot retriever, so M1, M2 and the graph can be trained in parallel by different people and
   ablated one at a time.
7. **Degrade gracefully.** If a learned part does not help, the rule path still gives a working
   product, and the paper reports a clean negative result.

## 1. Overview

Offline (built once, versioned):

```mermaid
flowchart LR
  raw["Enron maildir / CSV<br/>MeetingBank · QMSum"] --> ingest["Ingest<br/>parse · dedupe by doc_id<br/>strip quotes, signatures"]
  ingest --> thr["Threads and groups<br/>quote match, then<br/>subject + participants + time"]
  thr --> split["Split by unit<br/>groups + near copies · frozen"]
  split --> chunks["Chunks ≤256 tokens<br/>date · sender · subject header"]
  split --> labels["Labels L1–L6<br/>train groups only"]
  labels --> train["Train M1 · M2 · M3<br/>A100 MIG 20 GB"]
  chunks --> bm25[("BM25<br/>bm25s")]
  chunks --> faiss[("FAISS<br/>M1 vectors")]
  train --> faiss
  thr --> tgraph[("Temporal graph<br/>reply_to · supersedes")]
  train --> export["Export<br/>ONNX int8 · GGUF Q4"]
  bm25 --> art["artifacts/ + manifest.json"]
  faiss --> art
  tgraph --> art
  export --> art
  classDef trained fill:#fdf1e6,stroke:#b4540a,color:#14202b
  class train trained
```

Online, `/ask` (JSON) and `/ask/stream` (SSE; orange = trained models):

```mermaid
flowchart LR
  q["Question<br/>from the PWA"] --> plan["1 · QueryPlan<br/>window · intent<br/>corpus clock"]
  principal["Caller"] --> acl["Readable set<br/>once per principal"]
  plan --> ret["2 · Hybrid retrieval<br/>BM25 + M1, RRF<br/>top 50"]
  acl --> ret
  ret --> exp["3 · Graph expansion<br/>thread + supersedes<br/>at most +30"]
  exp --> m2["4 · M2 rerank<br/>≤30 × 256 tokens"]
  m2 --> gate{"5 · abstain gate<br/>non-empty ranked list AND<br/>(threshold off OR score ≥ τ_abstain)"}
  gate -->|no| nf["Not found"]
  gate -->|yes| res["6 · Temporal resolver<br/>as_of · current · changed"]
  res --> m3["7 · M3 answer<br/>≤4 chunks"]
  m3 --> cite["8 · Citation alignment"]
  res -.->|"sources, timeline, changed flag (~0.4 s; stream)"| ui["Phone"]
  cite -.->|"completed answer event (SSE)"| ui
  nf -.-> ui
  classDef trained fill:#fdf1e6,stroke:#b4540a,color:#14202b
  class ret,m2,m3 trained
```

## 2. Data contracts: `src/orgmemory/schemas.py`

| Record | Key fields | Written by | Read by |
|---|---|---|---|
| `Message` | doc_id, tenant, date (UTC), sender, recipients, subject, cleaned body, thread_id, group_id, split, participants, departments, visibility | Data | all |
| `Principal` | user_id, role (executive / head / employee), departments | Product (login) | access, pipeline |
| `Chunk` | `doc_id:i`, text with a `date \| sender \| subject` header | Data | Retrieval |
| `QueryPlan` | window, intent (as_of / current / history), now | Product | Retrieval |
| `Candidate` | doc_id, date, group_id, via, scores per stage | Retrieval, Graph | resolver, M3, API |
| `Resolution` | as_of, current, changed, timeline | resolver | M3, API, eval |
| `Answer` | found, sentences with cited doc_ids, timings | Summary | API, eval |
| `EvalItem` | question, window, intent, all versions, support ids; `gold()`, `stale_ids()`, `future_ids()` | annotators | eval |

- **`doc_id`** is the content hash of sender, date, subject and body (`EnronMessage.doc_id`), never a
  file path. CMU file names end with a dot (`allen-p/_sent_mail/1.`); Windows drops it on extraction
  and the Kaggle CSV keeps it, so paths differ between team members' machines.
- **Time**: all datetimes are UTC. `now` is the corpus clock (`corpus.now` in the config), never the
  machine clock; with the machine clock, "last year" means 2025 and matches nothing in Enron.
- **One organisation per index** (`tenant`). Enron e-mail and US city-council meetings are different
  organisations; one timeline mixing them means nothing. Both source types are supported; each is
  evaluated in its own tenant.

## 3. Offline pipeline

### 3.1 Ingest and cleaning [Data]
- Top-30 mailboxes by unique sent messages (`make stats`); deduplicate by `doc_id`.
- Remove quoted replies (`-----Original Message-----`, `----- Forwarded by`, Lotus Notes
  `To: … cc: … Subject:` blocks, `>` lines), signatures and disclaimers. Keep the removed quote in a
  side column: thread linking needs it.
- Drop and count in DATA.md: empty after cleaning, auto-notifications, mass mail (more than 50
  recipients), dates outside 1997–2002.
- Quote removal is not cosmetic. A reply that still contains the quoted question teaches M1 to "find
  the e-mail that quotes the query", a shortcut no real user's question offers.

### 3.2 Threads and groups [Data]
The CMU corpus has no `In-Reply-To` or `References` headers, so reply links are rebuilt, most
precise rule first:
1. **Quote match**: the quoted text (the first block of the `removed` column, after its header:
   Outlook, Lotus Notes in any layout, "X wrote:", "Original Text") starts with an earlier message's
   own text, up to 300 normalised characters (hash lookup; attachment markers ignored). If the quote
   header has a Subject line, it must be the parent's: a daily "Please see attached" is a new message
   each day. Own texts shorter than 40 characters ("Thanks, will do") match only when the quote
   header names their author ("you wrote:" names the reply's recipient) and they are at most 14 days
   older. When several authors' messages match and the header names none of them, no link is made,
   and the fallback does not guess either.
2. **Fallback**: an "RE:" message that quotes nothing (a quote whose parent is outside the corpus
   already says where the reply belongs, see 3); same normalised subject, the reply's sender is
   among the parent's recipients and is not its sender, the reply goes back to the parent's sender,
   and the parent is the latest such message in the 14 days before the reply. It often picks another
   message of the right conversation (hand check in DATA.md), so exact-parent uses take quote links
   only.
3. **Absent parent**: replies that quote the same message, when that message is not in the corpus,
   join one thread without a parent link (each within 14 days of the previous one).

A **thread** is a connected component of reply links. A **group** joins threads whose messages share
a non-generic normalised subject (generic: empty, "hi", "fyi", "meeting", "lunch", "update", ...)
**and** a participant (sender or recipient). A fixed "50 most frequent subjects" list was dropped:
it split real deals ("northwestern": 64 messages, March–November 2001, one group now). The shared
participant keeps unrelated matters with a common subject apart instead ("confidentiality
agreement": 122 messages from 44 senders, 6 groups). Groups joined by near-duplicate messages form the split unit (§3.3). Precision of each
rule comes from hand checks of random links (DATA.md).

**Groups do not hold the versions of a decision.** In 30 hand-verified changed decisions, the later
version shares a group with the earlier one in only 4 (and a thread in 1): an update usually comes
with a new subject ("longview dash" → "longview dash request", "pge/sierra pacific merger" → "enron
exits portland general"). Joining groups by content does not fix this: TF-IDF neighbour links chain
40–77% of the corpus into one component, which cannot be split. So two separate tools do the two jobs:
- **Content neighbours** (built with the change miner, #9): each message's 10 most similar earlier
  messages within 18 months (TF-IDF on subject and own text). In the 30 decisions, an earlier version
  is among the later one's 10 neighbours in 20; most misses are news digests, where the fact is one
  paragraph of many (chunk-level similarity in #17 is meant to recover them). Neighbours, not groups,
  propose change candidates (§7.1) and supersedes edges (§3.6).
- **Leakage guard** (§3.3): what keeps a decision out of both train and test.

### 3.3 Split [Data]
- **Unit**: groups joined by a near-duplicate message (cosine ≥ 0.9 among the content neighbours,
  both texts ≥ 30 words). The same text reaches several mailboxes or is re-sent under another subject;
  as separate groups, one copy could land in train and the other in test.
- Split by unit, seed 42, frozen at the *Data foundation* milestone, in two strata cut by message
  count: units flagged by the change-candidate miner (§7.1) go 30/15/55 to train/val/test, all other
  units 80/10/10. Commit `splits/enron_groups.csv.gz` (group_id → unit, split) with its checksum.
- Why the oversampling: about 1,300 groups hold a change announcement, two in three of them real,
  and only about one real change in three has its earlier version in the corpus (DATA.md): about 270
  usable decisions. A plain 10% test share would leave under 30; 50/10/40 reaches 100 test and 20
  dev questions with probability 0.65 and 0.81 (simulated), 30/15/55 with 0.92 and 0.96. The flag is a fixed rule on unlabelled text, applied before any
  question is written, so it adds no leakage; the cost, fewer candidate groups in train, is reported.
- Groups, not threads: an update of a decision often starts a new thread with the same subject, and
  a thread split can put the March version in train and the June version in test.
- **Leakage guard.** Groups do not hold every version of a decision (§3.2), so the split alone does
  not keep a test decision out of training. Once the dev and test questions are frozen, every message
  they cite (all versions), the threads and groups of those messages, their content neighbours and
  every near copy of these are removed from every training set (L1–L4, M1 negatives included). The
  number removed is reported in DATA.md.
- **The index holds all selected messages** (a company's mail is all searchable), **training labels
  come only from train units**, dev questions only from val units, test questions only from test
  units. This is the usual fixed-corpus, held-out-queries protocol (as in BEIR). Say so in the paper,
  so nobody reads "test messages in the index" as leakage.

### 3.4 Chunking [Data]
- Retrieval unit: the message. A message longer than 256 tokens becomes windows (stride 32). Every
  chunk starts with `YYYY-MM-DD | sender | subject`. The 256 tokens include that header and are
  counted with the bge-base tokenizer, so what the encoders and M3 see is what was counted; windows
  end on a word boundary (`ingest/chunk.py`, counts in DATA.md "Chunks").
- Quoted or forwarded text whose original is not in the corpus (no reply link, not held by another
  message) is indexed as up to 4 extra chunks of the forwarding message, marked `| forwarded`, so an
  "FYI" forward still finds what it carries and the answer can say who forwarded it. Messages that
  forward the same text join one near-duplicate cluster, so the guard and the metrics treat them as
  copies; the split units do not change.
- Chunk scores roll up to the message by max; all metrics are per `doc_id`.
- MeetingBank: one chunk per agenda-item segment; date = meeting date.

### 3.5 Labels: real text only, nothing generated [Data → model owners]

| Id | Query | Positive | Negatives | Used by |
|---|---|---|---|---|
| L1 Q→A | sentences ending in "?" from a train-group message, plus its subject | the reply linked by quote match (the subject rule often picks another message of the conversation; DATA.md), quotes removed, ≥10 tokens, sender among the parent's recipients | BM25 top-50 from **other** groups | M1, M2 |
| L2 subject→body | non-generic normalised subject | the body | in-batch | M1 (weak; at most as many as L1) |
| L3 QMSum | query | chunk holding a gold relevant span | other chunks of the same meeting | M1, M2 |
| L4 temporal | L1 query, window = [question date, +7 days] | the reply (inside the window) | same-group messages before the window (stale) and after it (not yet) | m2_time only |
| L5 grounded QA | QMSum query + 4 numbered chunks (≤3 gold, the rest from the same meeting) | the gold answer with `[n]` after each sentence | 15%: the query with chunks of a meeting from another domain → `NOT_FOUND` | M3 |
| L6 summaries | MeetingBank segment | human summary, only if the transcript supports it (DATA.md) | none | M3 (/summarize) |

Count every set after filtering and record it in DATA.md (L1 + L2 must clear the brief's 10k
labelled examples). Hand-check 200 L1 pairs and report the precision. The corpus audit estimates
only ~5,600 L1 pairs before the split, so L2 and L3 carry the volume for M1; if L1 falls short,
widen it with request sentences ("please send", "could you").

### 3.6 Temporal graph [Graph+Summary]
- Nodes: Message, Thread, Group, Person (from headers only). Topic (clusters of frozen-encoder
  embeddings) is used only to group the timeline screen.
- Edges: sent, received, reply_to (quote links only), in_thread, in_group, and **supersedes** (b → a) when a is in b's
  thread, group or content neighbours (§3.2), b is later, cos(a, b) ≥ τ_sup with the frozen `bge-base-en-v1.5`, and b is not an
  acknowledgement (≥15 tokens after cleaning). Tune τ_sup on dev; hand-check 100 edges and report
  the precision.
- Built deterministically, stored as a pickled NetworkX DiGraph. No spaCy NER: people come from
  headers, and NER on bodies costs time, adds noise and is never evaluated.

### 3.7 Artifacts [Product]
`artifacts/<version>/`: `chunks.parquet`, `bm25/`, `faiss.index` (a flat inner-product index is
exact and fast enough at ~10^5 vectors), `graph.pkl`, `models/{m1.onnx, m2.onnx, m3.gguf}`,
`manifest.json` (git commit, config hash, document count, hash of the encoder that embedded the
documents). The API refuses to start when the query encoder differs from the index encoder; mixing
them silently ruins retrieval.

## 4. Online pipeline (`/ask`)

| # | Stage | What it does | p95 target (measure) |
|---|---|---|---|
| 1 | QueryPlan [Product] | `dateparser` with `RELATIVE_BASE = corpus.now`; `get_date_data().period` turns "March 2000" into a month window; seasons and quarters from a small rule table; no date → [now, now]. Intent: as_of (a past window), current (no window, or "still / now / current"), history ("timeline", "how did … change"). English questions. | 10 ms |
| 2 | Hybrid retrieval [Retrieval] | bm25s top-100 + dense M1 top-100 → RRF (k = 60) → 50 messages; each retriever searches only the asker's readable set (§4.1). The deployed config uses ONNX int8 M1. | 80 ms |
| 3 | Graph expansion [Graph] | from the top 10: thread neighbours and the top supersedes hint in either direction; add only readable messages, capped at 30 and ranked by query-word overlap | 15 ms |
| 4 | M2 rerank [Retrieval] | up to 30 messages × one selected chunk each, ≤256 tokens (10 candidates in deployed row 10q) | 200 ms |
| 5 | Abstain gate | no ranked candidates, or configured threshold fails → "not found"; the resolver and answerer are skipped | — |
| 6 | Temporal resolver [Graph+Summary] | rule below | <1 ms |
| 7 | M3 [Summary] | ≤4 selected chunks (as_of, current, then ranked candidates), ≤150 new tokens | completed answer ≤8 s; SSE answer event follows generation |
| 8 | Citation alignment [Summary] | keep supported cited sources at τ_cite. Only if none remain supported, select the best-supported source if it meets τ_cite; otherwise leave the sentence uncited and let the UI flag it. | 30 ms |

The resolver is deterministic; all thresholds come from dev. `score` is the last ranking stage's
score (M2, or RRF when there is no reranker). It limits candidates to `resolver.pool` after the
relevance threshold, then uses the top candidate as anchor unless configured own-text matching picks
a better anchor from the first `resolver.anchor_from` candidates. Its chain includes same-group
candidates and the threshold-connected supersedes component. When own-text matching is configured,
same-thread and subject-linked candidates can join, subject links use the configured Jaccard limit,
and candidates must pass the own-text overlap filter.

`as_of` is the latest chain candidate on or before `plan.window.end`; `current` is the latest in the
chain. `changed` requires different `as_of` and current candidates; when a supersedes threshold is
configured, it also requires a supersedes path between them.

**Response order.** On `/ask/stream`, sources, timeline and the "decision changed" flag reach the phone
first (~0.4 s); after generation, the completed answer follows in an SSE event. `/ask` returns the
complete answer as JSON.

**Latency arithmetic to check in week 1.** A 1.5B Q4 model on an 8-core laptop CPU pre-fills on the
order of a few hundred tokens per second and decodes a few tens per second, so 1,600 prompt tokens
plus 150 new tokens is already about 10 s; hence ≤4 chunks, ≤1,024 prompt tokens and streaming. A
reranker the size of bge-reranker-base over 50 × 512 tokens takes seconds on a CPU; hence ≤30 × 256.
If M2 still misses its budget, switch to `cross-encoder/ms-marco-MiniLM-L-12-v2` (33M, English) and
report the trade-off.

### 4.1 Access control

People see answers only from what they may read. The check runs **before** retrieval: a language
model that has seen a confidential text can repeat it in other words, and no output filter or prompt
instruction reliably stops that. So the rule is that nothing downstream ever receives an unreadable
message.

| Role | Reads |
|---|---|
| executive | everything |
| head | everything of the departments they are responsible for, plus the employee rules |
| employee | messages they took part in (sender or recipient), department-visible items of their own departments, company-visible items |

- **Metadata at ingest.** Every message carries `participants`, `departments` and `visibility`
  (private, department, company). E-mail is private: an employee does not read the whole
  department's mail, only the mail they are on. Department and company visibility applies to meeting
  notes and documents. Departments come from `configs/org.yaml` (selected mailbox → department).
- **Default deny.** Missing metadata means private; an item with no participants and no department
  is readable by executives only.
- **Enforcement points.**
  1. `AccessIndex.readable(principal)` builds the readable set once per principal (cached).
  2. Retrievers score only readable messages. With ~10^5 vectors a masked flat index is exact and
     fast; filtering after ranking would leave restricted users with too few results.
  3. Graph expansion adds only readable neighbours: a supersedes edge can lead into another
     department's private mail.
  4. The reranker, resolver, timeline and the LLM prompt see only what came through.
  5. `Pipeline.ask` checks the output of every stage and raises `AccessViolation`: a leak is a bug
     that stops the request, never a silent result.
- **Answers.** A refusal for lack of access is identical to "not found", so the system never reveals
  that something exists. Answers for non-executives carry `scope: accessible` and the UI says "based
  on the sources you can access": an employee may see the March decision but not the June change.
- **Around the pipeline.** Caches are keyed by principal. The audit log records who asked, the role,
  whether an answer was found and which sources were cited; question text is not logged unless
  `access.log_questions` is on, because it is sensitive too. Digests and summaries are built per
  role. Models are trained only on data every role may read, since weights can memorise.
- **Evaluation.** 40 trap questions (an employee asks about another department's confidential
  matter) and every test question re-asked as each demo persona: the leak rate must be 0, refusals
  must be correct, and quality for executives must not drop. Reported as its own table.

## 5. Models

| | Backbone (licence) | Data | Training | Notes |
|---|---|---|---|---|
| **M1** retriever | BAAI/bge-base-en-v1.5, 110M (MIT) | L1, L2, L3 | CachedMultipleNegativesRankingLoss (effective batch 128, chosen on dev; mini-batch 64); no-duplicates batch sampler; proportional multi-dataset sampling; BM25 hard negatives from other groups; 1 epoch; bf16; weights averaged 0.5/0.5 with the zero-shot model; query 64 / document 256 tokens | Never same-group negatives (principle 3). Near-duplicates in a batch are false negatives: dedup by doc_id plus the no-duplicates sampler. |
| **M2** reranker | BAAI/bge-reranker-base, 278M (MIT); fallback MiniLM-L-12 | L1, L3; + L4 for m2_time | binary cross-entropy, 1 positive : 7 negatives, 256 tokens; negatives mined with the zero-shot hybrid B2, so M2 does not wait for M1; weights averaged 0.5/0.5 with the zero-shot model | Two variants on identical data: **m2_text** (no time) and **m2_time** (time tokens). |
| **M3** answerer | Qwen2.5-1.5B-Instruct (Apache-2.0) | L5, L6 | LoRA r = 16, α = 32, all linear projections; bf16; 2,048 tokens; loss on answer tokens only; 15% `NOT_FOUND` | Merge → GGUF Q4_K_M → llama.cpp. 7B zero-shot (Apache-2.0) as reference. No 3B run: budget, and Qwen2.5-3B is under the non-commercial Qwen Research licence. |
| M4 commitments | M3 + prompt | 200 hand-labelled sentences (evaluation only) | none | Tier 2 |

**M2 time tokens are words, not numbers.** A BERT-style tokenizer splits `Δ=+42` into arbitrary
pieces, and `+42` and `-42` differ by one easily ignored token. Use words the model knows:

```
query [SEP] [ref: Mar–May 2000] [doc: 15 Jun 2000, after ref, 1–4 weeks] chunk text
```

Relation: before / inside / after. Distance buckets: same day, ≤1 week, 1–4 weeks, 1–3 months,
3–12 months, >1 year. M2 sees no graph information, so the effect of time in the reranker (H2a) and
the effect of the graph (H2b) can be measured separately.

**Why M3 needs L5 and not the raw summaries.** Neither MeetingBank nor QMSum contains citations or
a "not found" case, so a model fine-tuned on plain summaries never learns to cite or to refuse. L5
puts real QMSum labels (query, gold span, gold answer) into exactly the prompt the product sends.
Answer-level citations come from the span annotations; sentence-level citations come from stage 8.

## 6. Baselines

All on the same corpus, chunks and index.
- **B0** BM25 (bm25s). **B1** zero-shot bge-base, dense only. **B2** B0 + B1 with RRF: the "plain
  RAG" of H2.
- **B3** B2 + the temporal resolver with no trained model: the heuristic a careful engineer would
  ship. The full system has to beat B3, not only B2; if it does not, that is the finding.
- Generation: Qwen2.5-1.5B zero-shot, Qwen2.5-7B zero-shot; Lead-3 and TextRank for summaries.

## 7. Evaluation

### 7.1 Question sets (verified by annotators; frozen at the *Evaluation sets* milestone)

| Set | Written from | standard | changed | unanswerable | total |
|---|---|---:|---:|---:|---:|
| dev | val groups | 20 | 20 | 10 | 50 |
| test | test groups | 110 | 100 | 40 | 250 |

- 300 questions in total, 50 of them for dev. Without a dev set, τ_rel, τ_sup, τ_abstain,
  RRF k and the expansion cap end up tuned on test, which is an automatic deduction.
- One `EvalItem` per question: question, window, intent, every version with its date, supporting
  messages. Gold, stale and future answers are derived from these, never typed by hand.
- Unanswerable: topics absent from the corpus, and as-of questions dated before the first version
  ("nothing was decided yet").
- Finding 100 changed decisions needs help: `make changes` lists messages that announce a change
  (a change cue such as "postponed", "instead" or "extended to" that a similar earlier message, one of
  its content neighbours (§3.2), does not use), with those earlier messages as hints. It runs on all
  messages before the split; a group is flagged when it holds an announcement, and the split is
  stratified by that flag (§3.3). In hand checks about two in three announcements are real changes,
  but the hint is the earlier version in only about one in six (DATA.md), so annotators confirm the
  change and search for the earlier version. The script proposes, people decide.
- An LLM may draft items from the source messages. Drafts are marked, checked by an annotator against
  those messages before the freeze, and counted in DATA.md and the paper (docs/ANNOTATION.md §2).
- Written before any model is trained, without looking at system outputs.
- Agreement: two annotators label 60 shared items independently (changed yes/no, gold doc). Report
  Cohen's κ for "changed" and exact agreement on the gold doc. A second person checking the first
  person's label is not independent and gives no valid κ.

### 7.2 Metrics

| Area | Metric | Questions |
|---|---|---|
| Retrieval | Recall@1/5/10, MRR@10 over `relevant_ids()` | answerable |
| Temporal | **Stale@1**: the pick is in `stale_ids()`, the outdated-decision error (headline). TA@1: the pick is `gold()`. Future@1 (as-of only) | changed |
| Change flag | precision, recall, F1 of `changed` | changed + standard |
| Abstention | refusal rate on unanswerable; false-refusal rate on answerable | all |
| Generation | faithfulness = share of answers with no unsupported claim. Human: 50 answers per system (M3, 1.5B zero-shot, 7B zero-shot), blind and shuffled, two annotators, κ. Automatic NLI proxy on all answers, with its agreement with the human labels | test |
| Summaries | ROUGE-1/2/L, BERTScore (secondary) | MeetingBank, QMSum test |
| System | p50/p95 per stage, time to first token, model sizes, peak RSS, cost per 1,000 queries | deployment image; CPU and RAM stated |

### 7.3 Statistics
- Trained models: 3 seeds, mean ± sd.
- System comparisons: **paired** bootstrap over questions (10,000 resamples) for the 95% CI of the
  difference, and McNemar's test for TA@1 and Stale@1. With 100 changed questions an unpaired CI is
  about ±10 points, too wide for the effects H2 expects.
- Every choice is frozen on dev; the test set runs once.

### 7.4 Hypotheses: every outcome maps to a verdict

| | Claim | Supported | Partly | Rejected |
|---|---|---|---|---|
| H1 | M1 beats B1 on Recall@5 (row 5 vs 2) | CI of Δ above 0 and Δ ≥ 5 | CI above 0, Δ < 5 | CI includes 0 |
| H2a | time tokens help: m2_time vs m2_text (10 vs 9) | Stale@1 lower, CI excludes 0 | | CI includes 0 |
| H2b | graph expansion helps (10 vs 8) | TA@1 higher, CI excludes 0 | | CI includes 0 |
| H2c | the full system beats the heuristic B3 (10 vs 4) | TA@1 higher, CI excludes 0 | | CI includes 0 |
| H2-NI | no loss on standard questions, all H2 comparisons | CI lower bound of ΔRecall@5 > −2 | | otherwise |
| H3 | LoRA lowers hallucination vs 1.5B zero-shot | CI of Δ excludes 0 | | CI includes 0 |

Report the 1.5B-vs-7B quality gap with its CI. Speed is a deployment measurement, not a hypothesis:
CPU decoding is memory-bound, so 7.6B / 1.5B parameters gives about 4.9× by construction; an
"at least 5× faster" hypothesis would pass or fail on arithmetic, not on the system.

### 7.5 Ablation table: `make reproduce`

| # | Retrieval | Graph | Rerank | Resolver | Role |
|---|---|---|---|---|---|
| 1 | BM25 | – | – | – | B0 |
| 2 | dense, zero-shot | – | – | – | B1 |
| 3 | hybrid, zero-shot | – | – | – | B2, plain RAG |
| 4 | hybrid, zero-shot | – | – | ✓ | B3, heuristic |
| 5 | dense, M1 | – | – | – | H1 |
| 6 | hybrid, M1 | – | – | – | |
| 7 | hybrid, M1 | – | m2_text | ✓ | |
| 8 | hybrid, M1 | – | m2_time | ✓ | H2b control |
| 9 | hybrid, M1 | ✓ | m2_text | ✓ | H2a control |
| 10 | hybrid, M1 | ✓ | m2_time | ✓ | **full system** |
| 11 | hybrid, M1 | ✓ | m2_time | – | resolver ablation |
| 10q | row 10 with int8 / Q4 models | ✓ | m2_time | ✓ | deployed system |

Columns: Recall@5 and MRR@10 (answerable); TA@1 and Stale@1 (changed); change-flag F1; refusal
accuracy; retrieval p95. Each row is a config override of `configs/default.yaml`, run by the same
`Pipeline` the API uses.

Error analysis categories, each with its share and 2–3 examples: date not stated in the question;
one person under several names; decision spread over several messages; text only in a missing
attachment; spam left after cleaning; thread reconstruction error; date parsing error; decision split
across groups; effective date ≠ message date ("from September the budget is …").

## 8. Deployment [Product]

`docker compose up` starts:
- **api**: python:3.11-slim, FastAPI, onnxruntime, faiss-cpu, bm25s, networkx; mounts `artifacts/`
  read-only and serves the PWA's static files.
- **llm**: the official llama.cpp server image (`ghcr.io/ggml-org/llama.cpp:server`) with `m3.gguf`,
  so llama-cpp-python never has to compile inside the API image.

Demo day:
- `make artifacts` verifies a local artifact bundle, or fetches it when `ARTIFACTS_URL` is set.
  Prepare the bundle and Docker images before running offline.
- Installing a PWA needs HTTPS (service workers). A phone opening `http://<laptop-ip>` will not
  install it, and venue Wi-Fi may isolate clients. Use a tunnel (e.g. cloudflared) or the phone's
  hotspot with a local CA. Backup: laptop browser in device mode, plus a pre-recorded demo video.
- Set Docker Desktop's CPU and RAM limits explicitly and report them with the latency numbers.
- Endpoints. Tier 0: `/ask` (JSON), `/ask/stream` (SSE), `/timeline`, `/health`, `/ready`
  (pipeline, messages and personas), `/personas`. Tier 1: `/summarize`. The inbox digest endpoint
  is `/inbox/digest`; `/commitments` and `/ingest` are planned, not implemented.
- Access: the PWA signs in with an account and uses its configured persona. `X-Persona` is accepted
  only when enabled for development and tests (or the CPU benchmark). The readable set is enforced
  before retrieval; the pipeline stages remain the same for each account.

## 9. Scope and critical path

| Tier | Content | When |
|---|---|---|
| 0, must | ingest, threads, group split; B0–B3 end to end; dev and test sets; M1; M2 (both variants); resolver; graph (reply, thread, supersedes); M3; eval harness and ablation; Docker on CPU; PWA with "Soruş" and "Zaman xətti" | needed for the grade |
| 1, should | change banner (free from the resolver); `/summarize`; human faithfulness evaluation; ONNX/GGUF benchmark; small usability test (5 people × 6 questions: time and correctness with OrgMemory vs a BM25 search box) | once Tier 0 works |
| 2, could | `/commitments` (M4), `/ingest`, a MeetingBank tenant with temporal questions, questions in Azerbaijani | only if ahead of plan |
| cut | ICSI (already inside QMSum), EmailSum (licence unclear), spaCy NER, 3B LoRA | |

Critical path, as GitHub milestones (due dates live there): **Data foundation** (change candidates mined, then
the stratified group split frozen; questions can only be written from frozen test groups) → **Evaluation sets frozen** → **Models and
ablation** (M1 and M2 train in parallel, since M2 uses B2 negatives; the corpus is then encoded with
M1) → **Product and deployment** → **Release v1.0-final**.

Fallbacks: if M1 cannot overfit a small subset by the *Evaluation sets* gate, Tier 2 is cut. If
m2_time is no better than m2_text on dev before the *Models and ablation* gate, the product ships
m2_text + resolver and the paper reports H2a as a negative result.

## 10. GPU budget (A100 MIG 20 GB; estimates, measure throughput on day 1)

| Job | GPU-hours |
|---|---:|
| M1, 3 seeds | 2–3 |
| Corpus encoding: zero-shot + 3 M1 seeds | ~0.3 (measured: 4.7 min per pass) |
| M2, 2 variants × 3 seeds | 3–4 |
| M3 LoRA 1.5B, 3 seeds | 5–6 |
| 7B zero-shot generation + NLI scoring | 1–2 |
| **Total** | **12–16** |

Measured on the Academy slice (team15, 12 Dec): A100 80GB PCIe MIG `2g.20gb`, 19.5 GiB, torch
2.11.0+cu128; bf16 matmul 40–50 TFLOPS. bge-base encodes 843 chunks/s in bf16 (the 237,712 chunks in
4.7 min, peak 1.0 GiB) but only 113 chunks/s in fp32, the sentence-transformers default: **every
GPU job runs in bf16** (`model_kwargs={"torch_dtype": torch.bfloat16}`, bf16 AMP for training).
The team has 145 GPU-hours of this slice, one job at a time, at most 8 h per job, so the estimate
above is about a tenth of the budget; the limit is the queue in the last week, not the hours.
Training throughput is measured on the first run of each model and written here.

## 11. Code layout (additions to the current repo)

```
src/orgmemory/
  schemas.py        data contracts (section 2)
  store.py          the corpus as JSONL messages and chunks
  access.py         readable sets, default deny, leak check (§4.1)
  pipeline.py       stage interfaces and the guarded pipeline; used by app/ and eval/
  registry.py       stage → name → implementation
  <module>/components.py   each module registers its implementations here
  utils/config.py   experiment config on top of configs/default.yaml
configs/dev.yaml    starting pipeline on the toy fixture: `make dev`
```

Every stage starts with a simple working implementation, so the system answers end to end from the
first day and each module replaces its own stage without waiting for the others
(CONTRIBUTING.md, "Working in parallel"; docs/WORKPLAN.md).

## 12. Decision log

Each row: the decision, the alternative it replaces, and why.

| # | Decision | Instead of | Why |
|---|---|---|---|
| 1 | Reply links from quote matching, then subject + participants + time | pairing via Message-ID / In-Reply-To | the CMU corpus has no In-Reply-To or References headers |
| 2 | Split by unit (groups of threads sharing a subject and a participant, joined by near-duplicate messages), plus a leakage guard that removes every cited message and its content neighbours from training | split by thread; groups by content links | versions of one decision must not straddle train and test; groups hold them in only 4 of 30 checked decisions, content links chain most of the corpus into one group |
| 3 | 250 test + 50 dev questions, incl. 40 + 10 unanswerable; all versions recorded per item; mining script; κ on 60 independent overlaps | 300 test questions, each checked by a second person | thresholds need dev; "not found" needs test items; κ needs independent labels |
| 4 | People from headers; supersedes defined (thread, group or content neighbour, later, cos ≥ τ, not an acknowledgement) with a frozen encoder; precision checked | spaCy NER on bodies; supersedes undefined | an undefined edge cannot be built or defended; NER is never evaluated |
| 5 | Time as bucketed words in M2; m2_text control; explicit resolver rule | raw `[Δ=+42 days]` tokens, no control | numbers tokenise badly; without a control "time helps" cannot be shown |
| 6 | M1 hard negatives: BM25 results from other groups and outside the content neighbours only | same thread, other dates | stage 1 must retrieve every version for stage 2 |
| 7 | M3 trained on the grounded L5 format; abstain gate; sentence citation alignment | plain MeetingBank / QMSum summaries | those summaries contain no citations and no "not found" |
| 8 | Baseline B3: hybrid retrieval + resolver, no training | baselines without temporal logic | the fair temporal baseline |
| 9 | A verdict for every outcome; H2 split into a, b, c; speed reported as a measurement | thresholds with gaps; speed inside H3 | verdicts fixed in advance; 7.6B / 1.5B ≈ 4.9× by construction |
| 10 | Stale@1 as headline; change-flag F1; abstention metrics; paired bootstrap + McNemar | temporal accuracy only; unpaired CIs | measures the exact error the product promises to avoid |
| 11 | bm25s; ≤30 × 256-token rerank; streaming; offline artifacts; HTTPS for the PWA; quantised quality reported | rank_bm25 / Pyserini; 50 × 512 rerank; blocking response | rank_bm25 loops over every document per query term in Python; Pyserini needs Java in the image; CPU budget |
| 12 | Data: Enron, MeetingBank, QMSum | also ICSI and EmailSum | ICSI is already part of QMSum; EmailSum's licence is unclear |
| 13 | M3 on Qwen2.5-1.5B (7B only as a zero-shot reference) | an extra 3B LoRA run | budget; Qwen2.5-3B has a non-commercial licence |
| 14 | Questions and answers in English, UI in Azerbaijani | Azerbaijani questions | bge-base-en-v1.5 is English-only and the corpus is English |
| 15 | Relative dates resolved against the corpus clock | the machine clock | otherwise "last year" means 2025 |
| 16 | One index per organisation (tenant); ACL field on every message | one shared index | Enron and city councils are different organisations; department heads must not see each other's mail |
| 17 | Contamination stated as a limitation | silence | Enron is part of The Pile, so pretrained models may have seen it; faithfulness is judged against the given context and unanswerable items probe memorisation |
| 18 | Split stratified by the change-candidate flag: flagged units 30/15/55, other units 80/10/10 (first planned 50/10/40) | a plain 80/10/10 split; 50/10/40 | ~1,300 flagged groups, ~270 usable changed decisions (only one real change in three has its earlier version in the corpus); 50/10/40 reaches 100 test questions with probability 0.65, 30/15/55 with 0.92 |
| 19 | Access filter before retrieval, per-principal readable set, guard after every stage; refusal looks like "not found" | filtering results or LLM output afterwards; per-department indexes; a vector database with filters | an LLM that saw a secret can paraphrase it; per-department indexes do not fit participant-level e-mail access; a masked flat index is exact at this size and adds no service |
| 20 | Evaluation items may be LLM-drafted from real messages, if marked and verified by an annotator; cross-annotation by people only | human-written items only | 340 items from four people in the time left; marking, human verification and a reported count keep the claim honest, and the drafting model is not part of the evaluated system |
