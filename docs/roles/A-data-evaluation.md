# Role A · Data and evaluation

[English](#english) · [Azərbaycanca](#azərbaycanca)

---

## English

### 1. The project on one page

**Goal.** OrgMemory answers questions from anyone in the organisation (executive, department head
or employee) using only the e-mail, meetings and documents that person may read. It cites a source
for every sentence and tells an outdated decision from the current one. It runs on a CPU and is used
from a phone.

**Research question.** How much do date information and a temporal document graph reduce the
outdated-decision error of retrieval-augmented answering, compared with plain RAG and with a simple
date-sorting heuristic?

**How an answer is made.** Question → time window and intent → readable set of the asker →
hybrid retrieval (BM25 + M1) → graph expansion → M2 reranking → temporal resolver (as-of, current,
changed) → M3 writes the answer from at most four readable chunks, with citations, or says "not found".

**Data.** Enron e-mail is the corpus the system serves and is tested on. QMSum teaches grounded
answering (queries with human answers and the transcript span they come from). MeetingBank teaches
summarisation. The three are never mixed in one index.

**What success means.** Headline metric Stale@1 (an older, superseded version ranked first) on 100
"decision changed" test questions, plus Recall@5, TA@1, refusal accuracy, faithfulness, leak rate 0
and CPU latency. Hypotheses H1–H3 with verdicts fixed in advance (docs/ARCHITECTURE.md §7.4).

**Milestones.** Data foundation 2 Dec · Evaluation sets frozen 5 Dec · Models and ablation 10 Dec ·
Product and deployment 14 Dec · Release v1.0-final 18 Dec 23:59 · Defence 20 Dec.

### 2. Your mission

You turn the raw corpus into a trustworthy foundation and, at the end, you are the person who makes
sure the results are measured honestly. Everything downstream inherits your mistakes: a leaked test
group, a wrong date, a quoted question left in a reply. Your work is invisible when it is right and
fatal when it is wrong.

### 3. What you own

| # | Task | Files | Days | Milestone | Depends on |
|---|---|---|---:|---|---|
| #1 | Ingest and clean the selected mailboxes, write `messages.jsonl` | `ingest/clean.py`, `ingest/build_messages.py` | 2.0 | Data foundation | — |
| #32 | Access metadata: departments, visibility, personas | `configs/org.yaml`, `ingest/build_messages.py` | 0.5 | Evaluation sets | #1 |
| #3 | Stratified group split, frozen with checksum | `ingest/split.py`, `splits/enron_groups.csv.gz` | 0.5 | Data foundation | #2 (C), #9 (B) |
| #11 | Training labels L1–L4 from train groups | `labels/qa_pairs.py`, `labels/subject_body.py`, `labels/temporal.py` | 1.5 | Evaluation sets | #3 |
| #19 | Ablation table, hypothesis verdicts, `make reproduce` | `eval/ablation.py`, `configs/ablation/*.yaml`, `Makefile` | 1.5 | Models and ablation | #10, #13–#18 |
| #20 | Error analysis, human faithfulness evaluation | `eval/errors.py`, `results/errors/` | 1.5 | Models and ablation | #19 |
| #23 | CPU benchmark and deployment note | `deploy/bench_cpu.py`, `results/bench/` | 1.0 | Product and deployment | #22 (D) |
| #30 | Release checklist, tag `v1.0-final` | `README.md`, `runs/` | 0.5 | Release | all |

Own work 9.0 days + shared work 4.75 days (75 questions + 10 trap questions, your paper sections
Introduction and Data, 3–4 slides, contribution statement). Your PRs are reviewed by **B**; you review **D**.

### 4. Interfaces

| You consume | From |
|---|---|
| Raw CMU archive (`make data`) | — |
| Reply links, threads, groups (`thread_id`, `group_id`) | C (#2) |
| Change-candidate flag per group | B (#9) |
| Metrics and statistical tests (`eval/metrics.py`, `eval/stats.py`) | B (#13) |
| Registered implementations of every stage | B, C, D |

| You produce | For |
|---|---|
| `data/interim/messages.jsonl` in the `store.py` format, with access metadata | everyone |
| `splits/enron_groups.csv.gz` + SHA-256 | everyone, question writers |
| L1–L4 label files (train/val only) | B (M1, M2) |
| Ablation table, verdicts, error analysis, benchmark | paper |

### 5. Build plan

1. **#1 Ingest.** Read the 30 mailboxes in `results/enron_stats/selected_users.txt` with
   `ingest/enron.py`. Deduplicate by `doc_id`. Strip quoted replies (`-----Original Message-----`,
   `----- Forwarded by`, Lotus `To: … cc: … Subject:` blocks, `>` lines), signatures and
   disclaimers; keep the removed quote in a side field (C needs it for threading). Drop and count:
   empty after cleaning, auto-notifications, more than 50 recipients, dates outside 1997–2002.
   Write messages with `store.write_jsonl`.
2. **#32 Access metadata.** Map each mailbox to a department in `configs/org.yaml`, cite the source
   in DATA.md. `participants` = sender + recipients; `departments` = departments of the mailboxes
   holding the message; e-mail `visibility = private`. Add one demo persona per role level, with
   aliases.
3. **#3 Split.** When C's groups and B's flag exist: split by `group_id`, seed 42, candidate groups
   50/10/40, other groups 80/10/10. Commit the file and its SHA-256. Record split sizes per stratum.
4. **#11 Labels.** L1 question→reply (question sentences of the parent, reply quote-stripped, ≥10
   tokens, sender among the parent's recipients), L2 subject→body (non-generic subjects, capped to
   the size of L1), L4 temporal triples (window = question date + 7 days). Train and val groups only.
   Hand-check 200 L1 pairs.
5. **#19 Ablation.** One config per row (rows 1–11 and 10q). `make reproduce` runs the frozen test
   set once per configuration and seed and prints the table with paired-bootstrap CIs and verdicts.
6. **#20 Errors.** Classify the errors of the full system into the categories of ARCHITECTURE §7.5;
   coordinate the blind human faithfulness rating (two annotators, κ).
7. **#23 Benchmark.** p50/p95 per stage, time to first token, model sizes, peak RSS, cost per 1,000
   queries, on a CPU with stated cores and RAM.
8. **#30 Release.** Fresh clone → `make setup` → `make reproduce` → same headline numbers; tag.

### 6. Mandatory decisions (do not change without a team decision recorded in ARCHITECTURE §12)

1. **`doc_id` is the key.** Never a file path (Windows drops the trailing dot of Enron file names).
2. **Quotes are removed before any label is built.** A reply that still contains the question
   teaches M1 a shortcut.
3. **The split unit is the group, stratified by the change-candidate flag, seed 42, frozen once.**
   No re-split after any question is written. Versions of one decision never straddle splits.
4. **The index holds all selected messages; labels come only from train groups;** dev questions
   only from val groups, test questions only from test groups.
5. **No generated data or labels.** LLM-drafted questions are allowed only when marked and verified by
   an annotator (docs/ANNOTATION.md §2, rule 3).
6. **Missing access metadata means private** (default deny). E-mail is never department-visible.
7. **The test set runs once,** after every threshold and model choice is frozen on dev.
8. **Statistics:** 3 seeds (13, 42, 2026), mean ± sd; paired bootstrap (10,000 resamples) for every
   comparison; McNemar for TA@1 and Stale@1; verdicts exactly as in ARCHITECTURE §7.4.
9. **The deployed (quantised) system is reported** next to full precision (row 10q).
10. **Every number in the paper comes from a file** in `results/` or `runs/` produced by a committed
    script.

### 7. Mandatory checks (a PR or milestone does not pass without them)

- [ ] Unit tests for every cleaning rule (quote block types, signature, empty, mass mail).
- [ ] A second member reads 20 random cleaned messages: no quoted text, no signature, dates correct.
- [ ] Counts for every drop rule in DATA.md; totals add up.
- [ ] `messages.jsonl` loads with `Store.from_jsonl`; every message has participants, departments,
      visibility; `make dev` works with it.
- [ ] Split: re-running reproduces the SHA-256; a test asserts no group in two splits; at least 400
      candidate groups in test.
- [ ] L1 precision on 200 hand-checked pairs reported; L1 + L2 ≥ 10,000; no val/test group in any label file.
- [ ] Ablation: test set used once (log the run IDs); every row has 3 seeds; CIs paired.
- [ ] `make reproduce` from a fresh clone gives the same table.
- [ ] Leak table (from B #33) is included in the results.

### 8. Numbers you report

DATA.md: corpus counts, drop counts, department sizes, split sizes, label counts and precision.
Paper: dataset table, split table, ablation table (main result), hypothesis verdicts, error
categories, faithfulness with κ, CPU deployment table.

### 9. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Ingest takes longer than planned | Ship #1 for 10 mailboxes first so others can start; extend later |
| Fewer than 400 candidate groups in test | Extend to the top-50 mailboxes before the split freezes, never after |
| L1 + L2 below 10,000 | Add request sentences ("please send", "could you") to L1 |
| Department mapping uncertain | Leave the mailbox without a department (private), note it |

### 10. Done when

The corpus, split and labels are frozen and documented; the ablation table with verdicts reproduces
from a clean clone; the release is tagged before the freeze.

### 11. Defence: you must be able to answer

- Why is the split by group and stratified by candidates, and why is that not leakage?
  *The flag comes from a fixed rule on unlabelled text, applied before any question was written; no
  label or model output influenced it.*
- How precise are your question→reply pairs, and how did you measure it? *200 hand-checked pairs.*
- What do paired bootstrap and McNemar tell you that a plain CI does not? *They compare the two
  systems on the same questions, removing between-question variance.*
- Why is the index allowed to contain test messages? *Fixed corpus, held-out questions, as in BEIR;
  no test label is used in training.*

### 12. Tools

Python `email`, pandas / pyarrow, scikit-learn (`GroupShuffleSplit`), hashlib, numpy / scipy,
psutil, PyYAML, pytest.

---

## Azərbaycanca

### 1. Layihə bir səhifədə

**Məqsəd.** OrgMemory təşkilatda hər kəsin (rəhbərin, şöbə müdirinin və ya işçinin) sualına yalnız
həmin şəxsin oxumağa icazəsi olan e-poçt, iclas və sənədlər əsasında cavab verir. Hər cümləyə mənbə
göstərir və köhnəlmiş qərarı cari qərardan ayırır. CPU-da işləyir, telefondan istifadə olunur.

**Elmi sual.** Tarix məlumatı və zaman qrafı "köhnəlmiş qərar" səhvini adi RAG-a və sadə "tarixə görə
sırala" heuristikasına nisbətən nə qədər azaldır?

**Cavab necə yaranır.** Sual → vaxt pəncərəsi və niyyət → soruşanın oxuya bildiyi məktublar →
hibrid axtarış (BM25 + M1) → qraf genişlənməsi → M2 ilə yenidən sıralama → zaman həlledicisi
(as-of, current, changed) → M3 ən çox dörd icazəli parçadan mənbəli cavab yazır və ya "tapılmadı" deyir.

**Data.** Enron e-poçtları sistemin işlədiyi və test olunduğu korpusdur. QMSum mənbəyə sadiq cavab
yazmağı öyrədir (sual, insan cavabı və cavabın götürüldüyü transkript hissəsi). MeetingBank xülasə
yazmağı öyrədir. Üçü heç vaxt bir indeksdə qarışmır.

**Uğur nə deməkdir.** Əsas metrika Stale@1 (köhnəlmiş versiyanın birinci göstərilməsi) 100 "qərar
dəyişib" test sualında; üstəlik Recall@5, TA@1, düzgün imtina, sadiqlik, sızma 0 və CPU gecikməsi.
H1–H3 hipotezlərinin hökm qaydaları əvvəlcədən sabitdir (docs/ARCHITECTURE.md §7.4).

**Mərhələlər.** Data təməli 2 dek · Qiymətləndirmə dəstləri 5 dek · Modellər və ablation 10 dek ·
Məhsul və deployment 14 dek · Buraxılış 18 dek 23:59 · Müdafiə 20 dek.

### 2. Missiyan

Xam korpusu etibarlı təmələ çevirirsən, sonda isə nəticələrin dürüst ölçülməsinə cavabdeh olan
sənsən. Aşağıdakı hər şey sənin səhvlərini miras alır: test qrupunun sızması, səhv tarix, cavabın
içində qalmış sual. Sənin işin düzgün olanda görünmür, səhv olanda isə layihəni batırır.

### 3. Sahib olduğun işlər

| # | Tapşırıq | Fayllar | Gün | Mərhələ | Asılıdır |
|---|---|---|---:|---|---|
| #1 | Seçilmiş qutuları oxumaq, təmizləmək, `messages.jsonl` yazmaq | `ingest/clean.py`, `ingest/build_messages.py` | 2,0 | Data təməli | — |
| #32 | İcazə metadatası: şöbələr, görünürlük, personalar | `configs/org.yaml`, `ingest/build_messages.py` | 0,5 | Qiym. dəstləri | #1 |
| #3 | Stratifikasiyalı qrup bölgüsü, checksum ilə | `ingest/split.py`, `splits/enron_groups.csv.gz` | 0,5 | Data təməli | #2 (C), #9 (B) |
| #11 | Train qruplarından L1–L4 etiketləri | `labels/qa_pairs.py`, `labels/subject_body.py`, `labels/temporal.py` | 1,5 | Qiym. dəstləri | #3 |
| #19 | Ablation cədvəli, hökmlər, `make reproduce` | `eval/ablation.py`, `configs/ablation/*.yaml`, `Makefile` | 1,5 | Modellər | #10, #13–#18 |
| #20 | Səhv analizi, insan sadiqlik qiymətləndirməsi | `eval/errors.py`, `results/errors/` | 1,5 | Modellər | #19 |
| #23 | CPU benchmark və deployment qeydi | `deploy/bench_cpu.py`, `results/bench/` | 1,0 | Məhsul | #22 (D) |
| #30 | Buraxılış yoxlaması, `v1.0-final` teqi | `README.md`, `runs/` | 0,5 | Buraxılış | hamısı |

Öz işin 9,0 gün + ortaq iş 4,75 gün (75 sual + 10 tələ sualı, paperdə Introduction və Data, 3–4 slayd,
contribution bəyanatı). Sənin PR-larını **B** yoxlayır, sən **D**-nin PR-larını yoxlayırsan.

### 4. İnterfeyslər

| Alırsan | Kimdən |
|---|---|
| Xam CMU arxivi (`make data`) | — |
| Cavab bağlantıları, zəncirlər, qruplar (`thread_id`, `group_id`) | C (#2) |
| Hər qrup üçün "qərar dəyişib" namizəd bayrağı | B (#9) |
| Metrikalar və statistik testlər | B (#13) |
| Hər mərhələnin qeydə alınmış implementasiyaları | B, C, D |

| Verirsən | Kimə |
|---|---|
| İcazə metadatası ilə `data/interim/messages.jsonl` (`store.py` formatı) | hamıya |
| `splits/enron_groups.csv.gz` + SHA-256 | hamıya, sual yazanlara |
| L1–L4 etiket faylları (yalnız train/val) | B (M1, M2) |
| Ablation cədvəli, hökmlər, səhv analizi, benchmark | paperə |

### 5. İş planı

1. **#1 Ingest.** `results/enron_stats/selected_users.txt`-dəki 30 qutunu `ingest/enron.py` ilə oxu.
   `doc_id` ilə təkrarları at. Sitatları (`-----Original Message-----`, `----- Forwarded by`, Lotus
   `To: … cc: … Subject:` blokları, `>` sətirləri), imzaları və disclaimer-ləri sil; silinən sitatı
   ayrıca sahədə saxla (C zəncirlər üçün ondan istifadə edir). At və say: təmizləndikdən sonra boş
   qalanlar, avtomatik bildirişlər, 50-dən çox alıcı, 1997–2002-dən kənar tarixlər. `store.write_jsonl`
   ilə yaz.
2. **#32 İcazə metadatası.** Hər qutunu `configs/org.yaml`-da bir şöbəyə bağla, mənbəni DATA.md-də
   göstər. `participants` = göndərən + alıcılar; `departments` = məktubu saxlayan qutuların şöbələri;
   e-poçt üçün `visibility = private`. Hər rol səviyyəsi üçün ləqəbli bir demo persona əlavə et.
3. **#3 Bölgü.** C-nin qrupları və B-nin bayrağı hazır olanda: `group_id` üzrə, seed 42, namizəd
   qruplar 50/10/40, qalanlar 80/10/10. Faylı və SHA-256-nı commit et, hər stratum üçün ölçüləri yaz.
4. **#11 Etiketlər.** L1 sual→cavab (ana məktubun sual cümlələri, sitatsız cavab, ≥10 token, göndərən
   ana məktubun alıcılarındandır), L2 mövzu→mətn (ümumi olmayan mövzular, L1 ölçüsü ilə məhdud),
   L4 zaman üçlükləri (pəncərə = sual tarixi + 7 gün). Yalnız train və val qrupları. 200 L1 cütünü
   əl ilə yoxla.
5. **#19 Ablation.** Hər sətir üçün bir config (1–11 və 10q). `make reproduce` dondurulmuş test
   dəstini hər konfiqurasiya və seed üçün bir dəfə işlədir, cədvəli paired-bootstrap CI-ları və
   hökmlərlə çap edir.
6. **#20 Səhvlər.** Tam sistemin səhvlərini ARCHITECTURE §7.5 kateqoriyalarına böl; kor insan sadiqlik
   qiymətləndirməsini (iki annotator, κ) koordinasiya et.
7. **#23 Benchmark.** Hər mərhələ üçün p50/p95, ilk tokenə qədər vaxt, model ölçüləri, pik RAM,
   1000 sorğunun xərci; nüvə və RAM sayı göstərilmiş CPU-da.
8. **#30 Buraxılış.** Təmiz klon → `make setup` → `make reproduce` → eyni əsas rəqəmlər; teq.

### 6. Mütləq qərarlar (komanda qərarı ARCHITECTURE §12-yə yazılmadan dəyişdirilmir)

1. **Açar `doc_id`-dir.** Heç vaxt fayl yolu deyil (Windows Enron fayl adlarının sonundakı nöqtəni silir).
2. **Sitatlar istənilən etiket qurulmazdan əvvəl silinir.** Sualı içində saxlayan cavab M1-ə saxta
   qısa yol öyrədir.
3. **Bölgü vahidi qrupdur, namizəd bayrağına görə stratifikasiya, seed 42, bir dəfə dondurulur.**
   Sual yazılmağa başlayandan sonra yenidən bölgü yoxdur. Bir qərarın versiyaları heç vaxt fərqli
   hissələrə düşmür.
4. **İndeksdə bütün seçilmiş məktublar var; etiketlər yalnız train qruplarından;** dev sualları
   yalnız val, test sualları yalnız test qruplarından.
5. **Data və etiketlər generasiya olunmur.** LLM ilə yazılmış sual qaralamasına yalnız işarələnəndə və
   annotator yoxlayanda icazə var (docs/ANNOTATION.md §2, 3-cü qayda).
6. **Metadata yoxdursa, məktub məxfidir** (default olaraq qadağan). E-poçt heç vaxt şöbəyə açıq deyil.
7. **Test dəsti bir dəfə işlədilir,** bütün hədlər və model seçimləri dev-də dondurulandan sonra.
8. **Statistika:** 3 seed (13, 42, 2026), orta ± sd; hər müqayisə üçün paired bootstrap (10 000);
   TA@1 və Stale@1 üçün McNemar; hökmlər dəqiq ARCHITECTURE §7.4-dəki kimi.
9. **Deploy olunan (kvantlaşdırılmış) sistem** tam dəqiqlikli versiyanın yanında göstərilir (10q sətri).
10. **Paperdəki hər rəqəm** commit olunmuş skriptin `results/` və ya `runs/`-a yazdığı fayldan gəlir.

### 7. Mütləq yoxlamalar (bunlarsız PR və ya mərhələ keçmir)

- [ ] Hər təmizləmə qaydası üçün unit test (sitat növləri, imza, boş, kütləvi məktub).
- [ ] Başqa üzv 20 təsadüfi təmizlənmiş məktubu oxuyur: sitat yox, imza yox, tarixlər düzgün.
- [ ] Hər atma qaydasının sayı DATA.md-dədir, cəmlər uyğun gəlir.
- [ ] `messages.jsonl` `Store.from_jsonl` ilə yüklənir; hər məktubda participants, departments,
      visibility var; `make dev` onunla işləyir.
- [ ] Bölgü: təkrar işlədəndə SHA-256 eyni çıxır; test heç bir qrupun iki hissədə olmadığını yoxlayır;
      test hissəsində ən azı 400 namizəd qrup var.
- [ ] 200 əl ilə yoxlanmış cütdə L1 dəqiqliyi yazılıb; L1 + L2 ≥ 10 000; heç bir etiket faylında
      val/test qrupu yoxdur.
- [ ] Ablation: test dəsti bir dəfə işlədilib (run ID-ləri qeyd olunub); hər sətir 3 seed ilə; CI-lar paired.
- [ ] Təmiz klondan `make reproduce` eyni cədvəli verir.
- [ ] Sızma cədvəli (B #33) nəticələrə daxildir.

### 8. Göstərdiyin rəqəmlər

DATA.md: korpus sayları, atılanlar, şöbə ölçüləri, bölgü ölçüləri, etiket sayları və dəqiqliyi.
Paper: data cədvəli, bölgü cədvəli, ablation cədvəli (əsas nəticə), hipotez hökmləri, səhv
kateqoriyaları, κ ilə sadiqlik, CPU deployment cədvəli.

### 9. Risklər və ehtiyat yolları

| Risk | Ehtiyat yolu |
|---|---|
| Ingest planlaşdırılandan uzun çəkir | Əvvəl 10 qutu üçün #1-i ver ki, digərləri başlasın; sonra genişləndir |
| Test hissəsində 400-dən az namizəd qrup | Bölgü donmadan əvvəl top-50 qutuya genişlən, sonra yox |
| L1 + L2 10 000-dən azdır | L1-ə xahiş cümlələrini əlavə et ("please send", "could you") |
| Şöbə bağlantısı şübhəlidir | Qutunu şöbəsiz burax (məxfi), qeyd et |

### 10. Hazır sayılır, əgər

Korpus, bölgü və etiketlər dondurulub və sənədləşib; hökmlü ablation cədvəli təmiz klondan
təkrarlanır; buraxılış freeze-dən əvvəl teqlənib.

### 11. Müdafiə: bu suallara cavab verə bilməlisən

- Bölgü niyə qrup üzrədir və namizədlərə görə stratifikasiya olunub, bu niyə sızma deyil?
  *Bayraq etiketsiz mətnə tətbiq olunan sabit qaydadan gəlir, heç bir sual yazılmamış tətbiq olunub;
  heç bir etiket və ya model nəticəsi ona təsir etməyib.*
- Sual→cavab cütlərin nə qədər dəqiqdir və bunu necə ölçdün? *200 əl ilə yoxlanmış cüt.*
- Paired bootstrap və McNemar adi CI-dan nəyi artıq göstərir? *İki sistemi eyni suallarda müqayisə
  edir, suallar arası fərqin təsirini çıxarır.*
- İndeksdə test məktublarının olmasına niyə icazə var? *Sabit korpus, ayrılmış suallar, BEIR-dəki
  kimi; heç bir test etiketi öyrətmədə işlənmir.*

### 12. Alətlər

Python `email`, pandas / pyarrow, scikit-learn (`GroupShuffleSplit`), hashlib, numpy / scipy, psutil,
PyYAML, pytest.
