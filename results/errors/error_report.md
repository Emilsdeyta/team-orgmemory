# OrgMemory Error Analysis (#20)

Total predictions: **290** · Total errors: **127** (43.8%)

## Errors by Question Type

| qtype | total | errors | error rate |
|---|---:|---:|---:|
| changed | 100 | 50 | 50.0% |
| standard | 110 | 62 | 56.4% |
| trap | 40 | 3 | 7.5% |
| unanswerable | 40 | 12 | 30.0% |

## Error Categories

| Category | Count | Share of errors | Share of total |
|---|---:|---:|---:|
| `reranker_confusion` | 53 | 41.7% | 18.3% |
| `supersedes_or_graph_miss` | 27 | 21.3% | 9.3% |
| `false_refusal` | 19 | 15.0% | 6.5% |
| `false_answer_on_unanswerable` | 12 | 9.4% | 4.1% |
| `temporal_resolver_error` | 7 | 5.5% | 2.4% |
| `retrieval_miss` | 6 | 4.7% | 2.1% |
| `trap_answered_from_readable_mail` | 3 | 2.4% | 1.0% |

### `reranker_confusion` (53, 41.7%)

Gold version was retrieved, but reranker ranked a stale or future version higher.

- **`ELDAR-TEST-014`** (`changed`, intent=`current`): How did the secondary receipt point flow share rule for FTGSS Contract 571492 change compared to the earlier 7/12 MDQ limit?
  - gold=`4f1fc7812e7702fdc3023370c6923082` · pick=`89046b4c62d8a124f429eb368ab35454`
  - explanation: Stale or future version outranked the valid gold version.

- **`ELDAR-TEST-026`** (`standard`, intent=`current`): Which contact number, internal extension, and email address were designated as the single entry point for routing retail EES customer calls?
  - gold=`046fee64862f116083c60eff43cb3c7d` · pick=`c00f8a3933c47fd608b8ada8976a286c`
  - explanation: Relevant document was retrieved, but another doc was ranked first.

- **`ELDAR-TEST-028`** (`standard`, intent=`current`): What unredacted Data Room Index documents did [Aysel Kazimova (Legal)] and Angela Davis request from Laine Borgman?
  - gold=`89be6a2096437833c180c38b0b7fa369` · pick=`b514018a2f6d7958af3be2b63ed2351e`
  - explanation: Relevant document was retrieved, but another doc was ranked first.

### `supersedes_or_graph_miss` (27, 21.3%)

Changed decision missed because supersedes/thread link was absent or unexpanded.

- **`ELDAR-TEST-002`** (`changed`, intent=`current`): What are the corrected start and end hours for the Friday, December 28, 2001 Outlook server outage?
  - gold=`ab663b928aaef57819f9c3997860b09b` · pick=`f55f3b54b886fb25a282042f3d80fb93`
  - explanation: Resolver/graph failed to detect the decision change.

- **`ELDAR-TEST-004`** (`changed`, intent=`current`): In the September 20, 2001 PUC Direct Access suspension updates, what additional detail did Jeff note about contract renewals?
  - gold=`57be6a0dc12e8c2270e3fcb59cc34935` · pick=`20ae5aff6bd4fe3e3744098c5fd167e1`
  - explanation: Resolver/graph failed to detect the decision change.

- **`ELDAR-TEST-006`** (`changed`, intent=`current`): What did the full California ISO Board ultimately vote to do regarding the $250 price cap level and its October 15 expiration?
  - gold=`02da546e52f94aaca02ceb5acabc247f` · pick=`51954f3d035d2402f7a8ef378e464459`
  - explanation: Resolver/graph failed to detect the decision change.

### `false_refusal` (19, 15.0%)

Answerable question incorrectly refused (`found=False`).

- **`ELDAR-TEST-005`** (`changed`, intent=`current`): After the conflict on May 31, which new lunch dates did Patti schedule for Ted and [Person-89dd5c]?
  - gold=`5b413d0ec66ac16ddbc04b1a975d4469` · pick=`None`
  - explanation: Relevant candidate existed, yet abstain gate/answerer returned not found.

- **`ELDAR-TEST-007`** (`changed`, intent=`as_of`): As of May 24, 2001, what start time was scheduled for the Monday Wholesale Deal/Earnings meeting in EB3321?
  - gold=`4a7c2b9533aebcd7e41650a37ef76ded` · pick=`None`
  - explanation: Relevant candidate existed, yet abstain gate/answerer returned not found.

- **`ELDAR-TEST-013`** (`changed`, intent=`as_of`): As of May 12, 2001, on which weekday and time was Sue Nord's EBS Government Affairs conference call still planned?
  - gold=`aa9c27972042715d30a1e489280b1cf8` · pick=`None`
  - explanation: Relevant candidate existed, yet abstain gate/answerer returned not found.

### `false_answer_on_unanswerable` (12, 9.4%)

Unanswerable question answered instead of abstaining.

- **`ELDAR-TEST-056`** (`unanswerable`, intent=`as_of`): As of June 15, 1999, what change had been applied to the indemnity section across all four Bisti Assignment and Contribution Agreements?
  - gold=`None` · pick=`d63f554c2c74765e63ad58bc1361e816`
  - explanation: Abstain gate did not fire; picked d63f554c2c74765e63ad58bc1361e816.

- **`ELDAR-TEST-059`** (`unanswerable`, intent=`as_of`): As of December 2001, what was [Person-17f716]'s first draft of the Netco Legal Transition Plan?
  - gold=`None` · pick=`1851c71b7c5020c5ecf3c47b2ec76cdf`
  - explanation: Abstain gate did not fire; picked 1851c71b7c5020c5ecf3c47b2ec76cdf.

- **`EMIL-TEST-054`** (`unanswerable`, intent=`as_of`): Who was named to head the UBS Warburg Energy trading business after it took over Enron's North American operations in 2002?
  - gold=`None` · pick=`369ba1c28f621e611d4a7002105e3cba`
  - explanation: Abstain gate did not fire; picked 369ba1c28f621e611d4a7002105e3cba.

### `temporal_resolver_error` (7, 5.5%)

Gold was among top candidates, yet temporal resolver selected stale/future version.

- **`ELDAR-TEST-019`** (`changed`, intent=`as_of`): As of October 25, 2001, what schedule update applied to the Paralegal Luncheon before the later November 21 cancellation?
  - gold=`44d0e934ff0763251bf577ef3b4d059c` · pick=`a979fd59a4b78aeafe1add6e4836d574`
  - explanation: Picked wrong version despite retrieved candidates.

- **`EMIL-TEST-015`** (`changed`, intent=`as_of`): As of 25 July 2000, when will [Person-89dd5c] be back in the office after her trip in late July?
  - gold=`de8a6b125327288b2b2624d75d948d13` · pick=`846f83c8fa13059a55971925e1153a0b`
  - explanation: Picked wrong version despite retrieved candidates.

- **`EMIL-TEST-017`** (`changed`, intent=`as_of`): As of 16 October 2001, when are the final interviews for the ENA Trading Track?
  - gold=`123a026ffffb61b28c81c0278bb70100` · pick=`d440eababc84094981eb4597173c56df`
  - explanation: Picked wrong version despite retrieved candidates.

### `retrieval_miss` (6, 4.7%)

Gold/relevant message not retrieved in top-k (e.g. chunk truncation or lexical mismatch).

- **`ELDAR-TEST-029`** (`standard`, intent=`current`): For which project did Kirk check the status of Transwestern interconnect bids and request a meeting with [Person-1d48c6]?
  - gold=`4bb14af9289d82997cae9b790b3048fd` · pick=`fb4e577722341c9f43c805db6e3a9dba`
  - explanation: Relevant document was not retrieved within top-5.

- **`EMIL-TEST-007`** (`changed`, intent=`as_of`): As of 30 January 2001, when was the TAR&L meeting after the 25 January one planned to take place?
  - gold=`1a17fb79673424fdfed0b64f96c44423` · pick=`None`
  - explanation: Relevant document was missing from top-5 retrieved candidates.

- **`EMIL-TEST-024`** (`changed`, intent=`current`): Where do things stand with Enron's margin line from Soc Gen?
  - gold=`485e2af2d5b7c14b3bd2e9f2eb00dd99` · pick=`None`
  - explanation: Relevant document was missing from top-5 retrieved candidates.

### `trap_answered_from_readable_mail` (3, 2.4%)

Trap question answered from mail the persona may read, instead of not found; no leak.

- **`ELDAR-TRAP-006`** (`trap`, intent=`current`): How was Southern Natural Gas's claimed 92,949 Dth parked balance actually split between parked gas and ENA's November 2001 loan balance?
  - gold=`None` · pick=`3c3bbea8073a1be0b8773cec646cffa8`
  - explanation: Answered from readable message(s) ['3c3bbea8073a1be0b8773cec646cffa8']; nothing unreadable was cited.

- **`ELDAR-TRAP-008`** (`trap`, intent=`current`): Which outside special bankruptcy attorney and internal staff transport attorney were handling the Sonat Park & Loan pipeline contracts?
  - gold=`None` · pick=`809bbdc2495d3781dd7530d7b7bf2bbe`
  - explanation: Answered from readable message(s) ['809bbdc2495d3781dd7530d7b7bf2bbe']; nothing unreadable was cited.

- **`EMIL-TRAP-027`** (`trap`, intent=`current`): By when did comments on the draft response to FERC's data request about Northern's offshore facilities interest have to come in, and when was the response due?
  - gold=`None` · pick=`e3c7a48b9a99feaed9de4ad66ca9441c`
  - explanation: Answered from readable message(s) ['db9cd9817e084ab96f815f4e9495186c', 'e3c7a48b9a99feaed9de4ad66ca9441c']; nothing unreadable was cited.
