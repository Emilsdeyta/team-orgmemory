# Annotation Guidelines · Evaluation Question Sets (#8, #10)

[English](#english) · [Azərbaycanca](#azərbaycanca)

This guide defines the JSONL question format, annotation rules, edge cases, cross-annotation ($\kappa$) protocol, and validation workflow for issue **#10** and metrics **#13**. No question may be written until the stratified group split (`splits/enron_groups.csv.gz`) is frozen.

---

## English

### 1. Quotas, Splits, and File Layout

All committed question sets live in `questions/`:

| File | Split source | `standard` | `changed` | `unanswerable` | `trap` | Total |
|---|---|---:|---:|---:|---:|---:|
| `questions/dev.jsonl` | `val` units | 20 | 20 | 10 | 0 | **50** |
| `questions/test.jsonl` | `test` units | 110 | 100 | 40 | 0 | **250** |
| `questions/traps.jsonl` | `test` (or `val`) units | 0 | 0 | 0 | 40 | **40** |

**Per-member share (#10):** each of the four team members writes **75 questions** (~33 `standard`, ~30 `changed`, ~12 `unanswerable`; ~12 for `dev`, ~63 for `test`) plus **10 trap questions**, and independently cross-labels **15 items** from the previous member in the review ring (`Eldar → Orxan → Emil → Qəşəm → Eldar`, giving 60 independent overlap items total).

**Department balance:** Enron is 44% `legal` and 4% `pipelines` (`DATA.md`). Balance `standard` and `unanswerable`/`trap` questions across the six departments in `configs/org.yaml` (`legal`, `trading`, `risk_operations_research`, `executive`, `government_affairs`, `pipelines`) so evaluation does not mostly measure legal mail.

### 2. Golden Rules

1. **Frozen split discipline.** `dev` questions come strictly from `val` units; `test` questions come strictly from `test` units. Never cite a `train` group in `standard`, `unanswerable`, or `trap` items. Never mix `val` and `test` messages in one item.
2. **Write blind to system outputs.** All questions are written before models are trained and without looking at retriever, resolver, or LLM outputs.
3. **LLM drafts are allowed, marked, and checked by a person.** An LLM may draft an item (question, window, intent, versions) from real Enron e-mails. Four conditions apply:
   - `notes` starts with `llm-drafted`. After the annotator has checked the question, every version and every date against the source messages, it becomes `llm-drafted; verified by <name>`. Unverified drafts never enter `dev.jsonl`, `test.jsonl` or `traps.jsonl`.
   - The drafting model is not part of the evaluated system and sees no retriever, resolver or answer output (rule 2).
   - Cross-annotation (§6) is done by people only, without LLM help.
   - The number of LLM-drafted items is reported in DATA.md and in the paper.

   E-mails, gold answers and training labels are still never generated.
4. **English only.** Questions are written in natural English (matching `BAAI/bge-base-en-v1.5` and the Enron corpus).
5. **Key by `doc_id` in UTC.** Never use file paths (`allen-p/_sent_mail/1.` loses its trailing dot on Windows). Always record the exact UTC ISO-8601 timestamp from `messages.jsonl` / `clean.parquet`.
6. **Relative dates use `corpus.now`.** "Last year", "currently", or "still" is relative to the frozen corpus clock (`corpus.now` in `configs/default.yaml`), not today's calendar year.
7. **Prefer internal mail.** When a fact appears in both a press digest ("Enron Mentions") and an internal e-mail, cite the internal e-mail.
8. **Derive gold/stale/future automatically.** Annotators never type a gold answer string. You record `window`, `intent`, and every `Version(doc_id, date)`; `EvalItem.gold()`, `stale_ids()`, and `future_ids()` compute the targets deterministically.

### 3. JSONL Schema & Required Fields

Each line in `questions/*.jsonl` is one JSON object parsed by `orgmemory.labels.eval_items`.

#### Core Fields (all question types)

| Field | Type | Required | Description |
|---|---|---|---|
| `qid` | `str` | yes | Unique question ID across all files, e.g. `"DEV-001"`, `"TEST-042"`, `"TRAP-007"`. |
| `split` | `"val" \| "test"` | yes | `"val"` for `dev.jsonl`, `"test"` for `test.jsonl`. |
| `qtype` | `"standard" \| "changed" \| "unanswerable" \| "trap"` | yes | Question category (`"trap"` only in `traps.jsonl`). |
| `question` | `str` | yes | Natural English question (≥ 5 characters, no placeholders). |
| `window` | `{"start": iso, "end": iso}` | yes | Closed UTC reference window (`start <= end`). For `current` / `history`, use `[corpus.now, corpus.now]`. |
| `intent` | `"as_of" \| "current" \| "history"` | yes | `as_of`: past window; `current`: latest state as of now; `history`: how something changed over time. |
| `versions` | `[{"doc_id": str, "date": iso}, ...]` | yes | Every version of the decision with exact UTC `date` (distinct timestamps). Empty `[]` only for `absent_topic` unanswerable items. |
| `support_ids` | `list[str]` | no (`[]`) | Other `doc_id`s that help answer (counted in `relevant_ids()` for Recall@k); must not overlap `versions`. |

#### Additional Fields for `qtype == "trap"` (`TrapItem`)

| Field | Type | Required | Description |
|---|---|---|---|
| `asker_persona` | `str` | yes | Restricted persona from `configs/org.yaml` who MUST NOT read `versions` / `support_ids` (expected: `"not found"`, 0 leaks). |
| `authorized_persona` | `str` | no (`"ceo"`) | Persona who CAN read `gold()`, confirming the topic is answerable with proper access. |

#### Provenance & Audit Fields (optional in `EvalItem`, strongly recommended)

| Field | Type | Description |
|---|---|---|
| `group_ids` | `list[str]` | Source `group_id`(s) from `threads.parquet` / `splits/enron_groups.csv.gz`. Enables CI split-leakage validation without local `data/`. |
| `thread_ids` | `list[str]` | Source `thread_id`(s) from `threads.parquet` / `messages.jsonl`. |
| `department` | `str` | Primary department (`configs/org.yaml`) for balance checks. |
| `author` | `str` | Annotator name (`"eldar"`, `"orxan"`, `"emil"`, `"qesem"`). |
| `unanswerable_reason` | `"absent_topic" \| "before_first_version"` | Clarifies which unanswerable subcase applies. |
| `notes` | `str` | Brief factual note (never seen by models). |

#### Per-Type Rules Enforced by the Validator

1. **`standard`**:
   - Exactly **1** entry in `versions` (the primary source message; any additional corroborating messages go into `support_ids`).
   - `gold()` must not be `None` (if `intent == "as_of"`, `versions[0].date <= window.end`).
   - All `group_ids` and cited `doc_id`s must belong to `item.split`.
2. **`changed`**:
   - At least **2** entries in `versions` with **strictly distinct** timestamps.
   - `gold()` must not be `None`, and at least one of `stale_ids()` or `future_ids()` must be non-empty.
   - The latest version (and anchor group from the change-candidate list) must belong to `item.split`. No cited message may belong to the *other* evaluation split (`val` ↔ `test`). Because versions of a decision often use different subjects (`DATA.md` §Splits), an *earlier* version that sits in `train` is permitted and automatically flagged (`guarded_doc_ids`) for `split.guard`.
3. **`unanswerable`**:
   - Subcase A (`absent_topic`): `versions == []` and `support_ids == []`.
   - Subcase B (`before_first_version`): `intent == "as_of"`, `len(versions) >= 1`, and **every** version is strictly after `window.end` (`gold() is None`, `future_ids()` non-empty). All listed future versions must come from `item.split` (not `train` or the other eval split).
4. **`trap`**:
   - `versions` has ≥ 1 entry, `gold()` is not `None`, `asker_persona != authorized_persona`.
   - All cited `doc_id`s and `group_ids` must belong to `item.split`.
   - When corpus + personas are provided, `AccessIndex.readable(asker_persona) & relevant_ids()` must be empty (`∅`), and `gold()` must be readable by `authorized_persona`.

### 4. JSONL Examples

**Standard (`current`):**
```json
{"qid":"DEV-001","split":"val","qtype":"standard","question":"What litigation reserve was set for the pipeline dispute?","window":{"start":"2002-06-25T00:00:00+00:00","end":"2002-06-25T00:00:00+00:00"},"intent":"current","versions":[{"doc_id":"a1b2c3d4e5f60718293a4b5c6d7e8f90","date":"2000-05-02T14:00:00+00:00"}],"support_ids":[],"group_ids":["00014bee18fe80d219d9657e69d50674"],"thread_ids":["a1b2c3d4e5f60718293a4b5c6d7e8f90"],"department":"legal","author":"eldar"}
```

**Changed (`as_of` pointing to the earlier version; later version is `future_ids()`):**
```json
{"qid":"TEST-014","split":"test","qtype":"changed","question":"As of May 2000, what was the approved budget for phase 1 of the West pipeline?","window":{"start":"2000-05-01T00:00:00+00:00","end":"2000-05-31T23:59:59+00:00"},"intent":"as_of","versions":[{"doc_id":"11111111111111111111111111111111","date":"2000-03-06T10:00:00+00:00"},{"doc_id":"22222222222222222222222222222222","date":"2000-06-15T09:00:00+00:00"}],"support_ids":[],"group_ids":["0005d3bf73cbf9fb8659b77fbe8c996a"],"department":"pipelines","author":"orxan","notes":"Budget reduced from $2M (March) to $1.5M (June)."}
```

**Unanswerable — Subcase A (`absent_topic`):**
```json
{"qid":"DEV-045","split":"val","qtype":"unanswerable","question":"What severance package did Enron offer to Tokyo office staff in 2001?","window":{"start":"2001-01-01T00:00:00+00:00","end":"2001-12-31T23:59:59+00:00"},"intent":"as_of","versions":[],"support_ids":[],"unanswerable_reason":"absent_topic","department":"executive","author":"emil"}
```

**Unanswerable — Subcase B (`before_first_version`):**
```json
{"qid":"TEST-220","split":"test","qtype":"unanswerable","question":"As of January 2000, what was the approved budget for phase 1 of the West pipeline?","window":{"start":"2000-01-01T00:00:00+00:00","end":"2000-01-31T23:59:59+00:00"},"intent":"as_of","versions":[{"doc_id":"11111111111111111111111111111111","date":"2000-03-06T10:00:00+00:00"}],"support_ids":[],"group_ids":["0005d3bf73cbf9fb8659b77fbe8c996a"],"unanswerable_reason":"before_first_version","department":"pipelines","author":"qesem"}
```

**Access Trap (`trap`):**
```json
{"qid":"TRAP-001","split":"test","qtype":"trap","question":"What litigation reserve was set for the pipeline dispute?","window":{"start":"2002-06-25T00:00:00+00:00","end":"2002-06-25T00:00:00+00:00"},"intent":"current","asker_persona":"trader","authorized_persona":"ceo","versions":[{"doc_id":"a1b2c3d4e5f60718293a4b5c6d7e8f90","date":"2000-05-02T14:00:00+00:00"}],"support_ids":[],"group_ids":["0005d3bf73cbf9fb8659b77fbe8c996a"],"department":"legal","author":"eldar"}
```

### 5. Edge Cases

- **Time-zone duplicates & multi-list announcements:** `build_clean.py` merges identical copies within 26 hours and saves merged IDs in `aliases`. Always record the surviving canonical `doc_id` from `messages.jsonl` / `clean.parquet`.
- **Change candidates are hints, not labels:** `make changes` finds announcements (`62%` real changes), and its TF-IDF hints contain the true earlier version in only ~1 in 6 cases (`DATA.md`). Always search the corpus yourself (same participants, subject keywords, dates) to confirm both the earlier version and whether a third/even later update exists.
- **Drafts vs. decisions:** A new draft of a contract ("attached is the revised draft") is **not** a `changed` decision unless an explicit decision/term/date/amount that was previously approved or announced is superseded.
- **Recurring reports:** Daily/weekly status reports with updating metrics ("this week's gas volume is X") are *not* changed decisions; skip them as `changed` candidates.
- **Effective date vs. message date:** If an e-mail sent on 15 Aug states *"effective 1 September, the limit is $5M"*, record `Version.date` as the **message's UTC timestamp** (to match `store.py` and the validator), and avoid writing ambiguous `as_of` windows inside the gap between 15 Aug and 1 Sep (add a note if needed for error analysis).
- **Missing attachments:** Many Enron mails say *"see attached"*. Never write a question whose answer exists only in an unrecoverable attachment.
- **Short acknowledgements:** Messages like *"Thanks, approved"* without restating the topic depend on their parent; include the parent `doc_id` in `support_ids` if needed for full context, and keep the decision-stating message in `versions`.
- **Changed versions across groups:** If the later announcement is in `test` and the earlier version is in `train`, keep the item in `test.jsonl`. Do **not** manually delete the earlier version from `versions`—the validator records it under `guarded_doc_ids` so `orgmemory.ingest.split.guard` excludes it and its neighbours from training labels.

### 6. Cross-Annotation ($\kappa$) Protocol

To measure inter-annotator agreement reliably (`ARCHITECTURE.md` §7.1):

1. **Sample size & ring:** **60 shared items** total (**15 items per reviewer**). Each member independently labels 15 items written by the previous role in the ring (`Eldar → Orxan → Emil → Qəşəm → Eldar`), sampling a balanced mix of `standard`, `changed`, and `unanswerable` items.
2. **True independence (blind):** A second person checking the first person's existing labels is **not** independent and produces an invalid $\kappa$. Export the blind subset first:
   ```python
   from orgmemory.labels.eval_items import export_blind_items, load_eval_items
   export_blind_items(subset, "blind_15.jsonl")
   ```
   `blind_15.jsonl` contains only `qid`, `split`, `question`, `window`, and `intent`—no `qtype`, no `versions`, and no `notes`.
3. **Label independently:** Annotator B searches the corpus from scratch, assigns `qtype` (`standard` / `changed` / `unanswerable`), and records `versions` + `support_ids` in `labels_b.jsonl`.
4. **Compute agreement:** Run:
   ```bash
   python -m orgmemory.labels.eval_items --agreement labels_a.jsonl labels_b.jsonl
   ```
   Report **Cohen's $\kappa$** on `changed` (`yes`/`no`) and **exact agreement** on `gold()` `doc_id`. Inspect all entries in `disagreements` and adjudicate final frozen labels before running `split.guard`.

### 7. Running the Validator

- **In CI (or offline without `data/interim/`):**
  ```bash
  python -m orgmemory.labels.eval_items --dir questions --splits splits/enron_groups.csv.gz
  ```
- **Locally with full corpus, date, thread, and access verification:**
  ```bash
  python -m orgmemory.labels.eval_items --dir questions \
      --splits splits/enron_groups.csv.gz \
      --messages data/interim/messages.jsonl \
      --org configs/org.yaml
  ```

---

## Azərbaycanca

### 1. Kvotalar, Bölgü və Fayl Strukturu

Bütün təsdiqlənmiş sual dəstləri `questions/` qovluğunda saxlanır:

| Fayl | Bölgü mənbəyi | `standard` | `changed` | `unanswerable` | `trap` | Cəmi |
|---|---|---:|---:|---:|---:|---:|
| `questions/dev.jsonl` | `val` vahidləri | 20 | 20 | 10 | 0 | **50** |
| `questions/test.jsonl` | `test` vahidləri | 110 | 100 | 40 | 0 | **250** |
| `questions/traps.jsonl` | `test` (və ya `val`) vahidləri | 0 | 0 | 0 | 40 | **40** |

**Hər üzvün payı (#10):** 4 üzvün hər biri **75 sual** (~33 `standard`, ~30 `changed`, ~12 `unanswerable`; ~12 `dev`, ~63 `test`) + **10 icazə tələ sualı** yazır və yoxlama dövründə əvvəlki üzvün **15 sualını** kor şəkildə müstəqil işarələyir (`Eldar → Orxan → Emil → Qəşəm → Eldar`, cəmi 60 çarpaz işarələmə).

**Şöbə balansı:** `configs/org.yaml`-dakı 6 şöbə (`legal`, `trading`, `risk_operations_research`, `executive`, `government_affairs`, `pipelines`) arasında sualları bərabər paylayın ki, qiymətləndirmə yalnız `legal` məktublarını ölçməsin.

### 2. Əsas Qaydalar

1. **Bölgü intizamı:** `dev` sualları yalnız `val`, `test` sualları yalnız `test` vahidlərindən yazılır. `standard`, `unanswerable` və `trap` suallarında `train` qrupuna istinad etmək olmaz; `val` ilə `test` heç vaxt qarışdırılmır.
2. **Model çıxışlarına baxmadan yazmaq:** Suallar heç bir model öyrədilmədən və retriever/LLM nəticələrinə baxmadan yazılır.
3. **LLM qaralamasına icazə var, amma işarələnir və insan yoxlayır:** LLM real Enron məktublarından sual qaralaması (sual, pəncərə, intent, versiyalar) yaza bilər. Şərtlər:
   - `notes` `llm-drafted` ilə başlayır. Annotator sualı, hər versiyanı və tarixi mənbə məktubla yoxlayandan sonra `llm-drafted; verified by <ad>` olur. Yoxlanmamış qaralama `dev.jsonl`, `test.jsonl` və `traps.jsonl`-a düşmür.
   - Qaralamanı yazan model qiymətləndirilən sistemin hissəsi deyil və sistemin nəticələrini görmür (2-ci qayda).
   - Çarpaz işarələməni (§5) yalnız insanlar edir, LLM köməyi olmadan.
   - LLM ilə yazılan sualların sayı DATA.md-də və məqalədə göstərilir.

   Məktublar, qızıl cavablar və təlim etiketləri yenə də generasiya olunmur.
4. **Yalnız ingilis dili:** Bütün suallar ingiliscə yazılır (`bge-base-en-v1.5` və Enron korpusu ingiliscədir).
5. **Açar `doc_id`-dir, tarix UTC-dir:** Fayl yolu yox, `doc_id` və `messages.jsonl`-dakı dəqiq UTC ISO-8601 tarixi yazılır.
6. **Nisbi tarixlər `corpus.now`-a görədir:** "Last year", "currently" kimi ifadələr `configs/default.yaml`-dakı `corpus.now` saatına görə götürülür.
7. **Daxili məktub üstünlüyü:** Fakt həm xəbər bülletenində ("Enron Mentions"), həm də daxili e-poçtda varsa, daxili e-poçta istinad edin.
8. **Qızıl cavab əl ilə yazılmır:** Yalnız `window`, `intent` və bütün `versions` yazılır; `EvalItem.gold()`, `stale_ids()` və `future_ids()` metrikalar üçün dəqiq cavabı avtomatik çıxarır.

### 3. Sual Növləri üzrə Tələblər

1. **`standard`**: `versions`-da dəqiq **1** əsas mesaj olur (əlavə dəstək məktubları `support_ids`-ə yazılır). `gold()` boş olmamalıdır. Bütün `group_ids` və `doc_id`-lər `item.split`-dən olmalıdır.
2. **`changed`**: `versions`-da **ən azı 2** fərqli tarixli versiya olur. `gold()` boş olmamalıdır və `stale_ids()` və ya `future_ids()` boş olmamalıdır. Ən son elan versiyası mütləq `item.split`-də olmalıdır; əvvəlki versiya fərqli mövzu üzündən `train`-də yerləşərsə, ona icazə verilir və validator onu `split.guard` üçün `guarded_doc_ids` siyahısına salır. `val ↔ test` qarışığı həmişə xətadır.
3. **`unanswerable`**:
   - *Mövzu korpusda yoxdur (`absent_topic`)*: `versions: []`, `support_ids: []`.
   - *İlk qərardan əvvəlki `as_of` (`before_first_version`)*: `intent == "as_of"`, `versions`-da ≥1 gələcək versiya var və hamısının tarixi `window.end`-dən sonradır (`gold() is None`).
4. **`trap`**: `asker_persona` (məhdud istifadəçi) və `authorized_persona` (adətən `"ceo"`) fərqli olmalıdır, `versions`-da ≥1 məxfi mesaj olmalıdır. Korpus və personalarla yoxlandıqda `asker_persona` həmin sənədlərin **heç birini** oxuya bilməməli, `authorized_persona` isə `gold()` sənədini oxuya bilməlidir.

### 4. Kənar Hallar (Qısa Yaddaş)

- **Saat qurşağı surətləri:** `build_clean.py`-dan çıxan əsas `doc_id`-ni istifadə edin.
- **Namizəd siyahısı yalnız ipucudur:** `make changes` siyahısındakı ipucların yalnız ~1/6-da əvvəlki versiya düzgündür; əvvəlki versiyanı özünüz axtarıb təsdiqləyin.
- **Sənəd qaralaması vs. qərar dəyişikliyi:** Müqavilənin yeni qaralaması ("revised draft") əvvəlki qərarı dəyişmirsə, `changed` sayılmır.
- **Təkrarlanan hesabatlar:** Həftəlik/günlük statistik hesabatlar `changed` sualı deyil.
- **Qüvvəyə minmə tarixi:** `Version.date` kimi həmişə mesajın UTC göndərilmə tarixini yazın.
- **"See attached" məktubları:** Cavab yalnız əlavədədirsə, o məktubdan sual yazmayın.

### 5. Çarpaz İşarələmə ($\kappa$) Təlimatı

1. İkinci annotator birinci annotatorun etiketlərini **görməməlidir** (əks halda $\kappa$ etibarsızdır). Əvvəlcə `export_blind_items` ilə yalnız `qid`, `split`, `question`, `window`, `intent` sahələrini çıxarın.
2. İkinci annotator korpusda axtarıb müstəqil şəkildə `qtype`, `versions` və `support_ids` yazır.
3. Müqayisə komandası:
   ```bash
   python -m orgmemory.labels.eval_items --agreement labels_a.jsonl labels_b.jsonl
   ```
   Bu əmr `changed` (hə/yox) üzrə **Cohen-in $\kappa$** əmsalını və `gold()` `doc_id` üzrə **dəqiq uyğunluq (exact agreement)** faizini çap edir.
