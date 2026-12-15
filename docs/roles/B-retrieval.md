# Role B · Retrieval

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
answering. MeetingBank teaches summarisation. The three are never mixed in one index.

**What success means.** Headline metric Stale@1 on 100 "decision changed" test questions, plus
Recall@5, TA@1, refusal accuracy, faithfulness, leak rate 0 and CPU latency. Hypotheses H1–H3 with
verdicts fixed in advance (docs/ARCHITECTURE.md §7.4).

**Milestones.** Data foundation 2 Dec · Evaluation sets frozen 5 Dec · Models and ablation 10 Dec ·
Product and deployment 14 Dec · Release v1.0-final 18 Dec 23:59 · Defence 20 Dec.

### 2. Your mission

You build the models that find the right message and you prove, with numbers, that they help. Two of
the three hypotheses are yours: H1 (a fine-tuned M1 beats the off-the-shelf encoder) and H2a (time
tokens in M2 reduce outdated answers). You also own the metrics everybody reports with, so a bug in
your code is a bug in every table of the paper.

### 3. What you own

| # | Task | Files | Days | Milestone | Depends on |
|---|---|---|---:|---|---|
| #5 | Baselines B0–B2: BM25, zero-shot dense, RRF | `retrieval/bm25.py`, `retrieval/dense.py`, `retrieval/fusion.py`, `retrieval/components.py` | 1.5 | Data foundation | #4 (C) |
| #9 | "Decision changed" candidates, before the split | `labels/change_mining.py` | 1.5 | Data foundation | #2 (C) |
| #13 | Metrics, paired bootstrap, McNemar | `eval/metrics.py`, `eval/stats.py` | 1.5 | Evaluation sets | #8 (D) |
| #14 | M1 retriever, 3 seeds, corpus encoding | `retrieval/train_m1.py`, `configs/m1.yaml` | 1.5 | Models and ablation | #11 (A) |
| #15 | M2 reranker: `m2_text` and `m2_time`, 3 seeds each | `retrieval/train_m2.py`, `retrieval/rerank.py` | 2.0 | Models and ablation | #5, #11 |
| #33 | Access-aware retrieval and the leak evaluation | `retrieval/*.py`, `eval/access_eval.py` | 0.5 | Models and ablation | #5, #10, #13 |
| #25 | `/summarize` endpoint | `app/summarize.py` (router, D mounts it) | 0.5 | Product and deployment | #18 (C) |

Own work 9.0 days + shared work 4.75 days (75 questions + 10 trap questions, paper sections
Experimental Setup and Results, 3–4 slides, contribution statement). Your PRs are reviewed by **C**;
you review **A**.

### 4. Interfaces

| You consume | From |
|---|---|
| `messages.jsonl`, chunks | A (#1), C (#4) |
| Groups and threads | C (#2) |
| L1–L4 labels, frozen split | A (#3, #11) |
| `EvalItem` question files and validator | D (#8), everyone (#10) |

| You produce | For |
|---|---|
| Retrievers `bm25s`, `dense`, `hybrid` and rerankers `m2_text`, `m2_time`, registered in `retrieval/components.py` | the pipeline, A's ablation |
| Change-candidate flag per group + ranked lists per split | A (split), question writers |
| `eval/metrics.py`, `eval/stats.py` | A (ablation), everyone |
| M1 / M2 checkpoints, encoded corpus, manifest with encoder hash | D (ONNX export), the index |

### 5. Build plan

1. **#5 Baselines.** `bm25s` over chunks; `BAAI/bge-base-en-v1.5` zero-shot with a FAISS flat
   inner-product index; RRF with k = 60; chunk scores roll up to messages by max. Register each
   (`bm25s`, `dense`, `hybrid`), switch in `configs/dev.yaml`, run the contract tests. Record CPU
   retrieval latency.
2. **#9 Mining.** On all groups, before the split: same-group pairs where the later message has a
   change cue or a different amount, date or percentage; filter recurring report subjects. Output a
   flag per group for A and, after the split, ranked candidate lists for val and test. Estimate the
   precision on 50 sampled candidates. Start from `scripts/audit_enron.py`.
3. **#13 Metrics.** Recall@1/5/10 and MRR@10 over `relevant_ids()`; TA@1, Stale@1, Future@1 from
   `EvalItem.gold()`, `stale_ids()`, `future_ids()`; change-flag precision/recall/F1; refusal and
   false-refusal rates; paired bootstrap (10,000) and McNemar. Unit-test against hand-computed values.
4. **#14 M1.** Contrastive fine-tuning with `CachedMultipleNegativesRankingLoss` (effective batch 512,
   mini-batch 64), no-duplicates sampler, proportional sampling of L1/L2/L3, hard negatives from BM25
   **in other groups only**, 1–2 epochs, bf16. Overfit 200 pairs first. Three seeds. Encode the corpus
   and write the encoder hash into the manifest.
5. **#15 M2.** Cross-encoder `BAAI/bge-reranker-base` (fallback MiniLM-L-12), BCE, 1 positive : 7
   negatives mined with B2, 256 tokens. Two variants on identical data: `m2_text` (no time) and
   `m2_time` (time as words: `[ref: Mar–May 2000] [doc: 15 Jun 2000, after ref, 1–4 weeks]`).
   Three seeds each.
6. **#33 Access.** The real retrievers score only readable messages: a boolean mask on the flat
   index and on BM25 scores. Collect the 40 trap questions written by the team, re-ask every test
   question as each persona, report leak rate, refusal accuracy and executive-quality change.
7. **#25 `/summarize`.** A FastAPI router in `app/summarize.py` that calls M3 on an uploaded meeting
   segment; D mounts it in `api.py`.

### 6. Mandatory decisions

1. **Filter before ranking.** Retrievers score only the readable set. Filtering top-k afterwards is
   forbidden: it starves restricted users and risks leaks.
2. **`bm25s`, not `rank_bm25`** (Python loop over every document per query term; too slow).
3. **M1 never uses same-group messages as negatives.** Stage 1 must retrieve every version of a
   decision; choosing between them is stage 2's job.
4. **Train on train groups only;** tune on dev only; never look at test numbers before the final run.
5. **`m2_text` and `m2_time` are trained on identical data;** the only difference is the time
   tokens. Without this control "time helps" cannot be claimed.
6. **Time is written as words, not raw numbers** (tokenisers split numbers arbitrarily).
7. **Metrics use `EvalItem.gold()`, `stale_ids()`, `future_ids()`;** nobody re-implements "the valid
   version" anywhere else.
8. **Mining proposes, people decide.** No candidate becomes a question until a person
   has verified it against the source messages.
9. **The query encoder must match the index encoder;** the manifest records the hash, and changing
   M1 means re-encoding the corpus.
10. **Every run** has a config file, a seed and exported metrics in `runs/`; checkpoints stay out of git.

### 7. Mandatory checks

- [ ] Each new retriever/reranker passes `tests/test_contracts.py` (readable-only, sorted, same set).
- [ ] B0–B2 numbers on dev are recorded **before** M1 training starts.
- [ ] Every training script overfits a tiny subset (~200 pairs) before a full run.
- [ ] Runs are resumable from checkpoints; GPU time is booked in the team queue.
- [ ] Metrics are unit-tested against hand-computed examples, including a "changed" item.
- [ ] Candidate-flag file exists before A runs the split; precision on 50 samples is in DATA.md.
- [ ] M2 latency checked: ≤30 candidates × 256 tokens within ~200 ms on CPU, else MiniLM.
- [ ] Leak rate 0 on traps and persona re-runs.

### 8. Numbers you report

Dev and test: Recall@k, MRR@10 for B0, B1, B2, M1 (3 seeds); TA@1, Stale@1 for m2_text vs m2_time;
H1 and H2a verdicts with paired CIs; leak table; retrieval latency. Paper: Experimental Setup
(training details) and Results.

### 9. Risks and fallbacks

| Risk | Fallback |
|---|---|
| M1 does not beat B1 on dev | Report H1 as rejected; keep B2 hybrid in the product |
| m2_time no better than m2_text on dev | Product ships m2_text + resolver; H2a reported as negative |
| bge-reranker-base too slow on CPU | Switch to `cross-encoder/ms-marco-MiniLM-L-12-v2`, report the trade-off |
| GPU slot lost mid-run | Resume from the last checkpoint |

### 10. Done when

Baselines, M1 and both M2 variants are trained, registered, tested and measured on dev with 3
seeds; metrics are trusted by the whole team; leak rate is 0.

### 11. Defence: you must be able to answer

- Why are hard negatives taken only from other groups? *Same-group messages are other versions of
  the answer; pushing them away would hide exactly what the reranker and resolver must see.*
- Did time tokens help? How do you know? *m2_time vs m2_text on identical data, paired CI on Stale@1.*
- Why a bi-encoder first and a cross-encoder second? *Speed over the whole corpus vs precision on 30.*
- How do you guarantee no leak? *Readable mask before scoring, contract tests, pipeline guard, 0 on traps.*

### 12. Tools

bm25s, sentence-transformers, faiss-cpu, transformers, torch (bf16), numpy / scipy, W&B or MLflow,
pytest.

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
yazmağı, MeetingBank xülasə yazmağı öyrədir. Üçü heç vaxt bir indeksdə qarışmır.

**Uğur nə deməkdir.** Əsas metrika Stale@1 100 "qərar dəyişib" test sualında; üstəlik Recall@5, TA@1,
düzgün imtina, sadiqlik, sızma 0 və CPU gecikməsi. H1–H3 hökm qaydaları əvvəlcədən sabitdir.

**Mərhələlər.** Data təməli 2 dek · Qiymətləndirmə dəstləri 5 dek · Modellər və ablation 10 dek ·
Məhsul və deployment 14 dek · Buraxılış 18 dek 23:59 · Müdafiə 20 dek.

### 2. Missiyan

Doğru məktubu tapan modelləri qurursan və onların kömək etdiyini rəqəmlə sübut edirsən. Üç
hipotezdən ikisi sənindir: H1 (fine-tune olunmuş M1 hazır encoder-dən yaxşıdır) və H2a (M2-dəki zaman
tokenləri köhnəlmiş cavabları azaldır). Hamının istifadə etdiyi metrikalar da sənindir: sənin
kodundakı bug paperin hər cədvəlindəki bug-dır.

### 3. Sahib olduğun işlər

| # | Tapşırıq | Fayllar | Gün | Mərhələ | Asılıdır |
|---|---|---|---:|---|---|
| #5 | B0–B2: BM25, zero-shot dense, RRF | `retrieval/bm25.py`, `retrieval/dense.py`, `retrieval/fusion.py`, `retrieval/components.py` | 1,5 | Data təməli | #4 (C) |
| #9 | "Qərar dəyişib" namizədləri, bölgüdən əvvəl | `labels/change_mining.py` | 1,5 | Data təməli | #2 (C) |
| #13 | Metrikalar, paired bootstrap, McNemar | `eval/metrics.py`, `eval/stats.py` | 1,5 | Qiym. dəstləri | #8 (D) |
| #14 | M1 retriever, 3 seed, korpusun kodlanması | `retrieval/train_m1.py`, `configs/m1.yaml` | 1,5 | Modellər | #11 (A) |
| #15 | M2 reranker: `m2_text` və `m2_time`, hərəsi 3 seed | `retrieval/train_m2.py`, `retrieval/rerank.py` | 2,0 | Modellər | #5, #11 |
| #33 | İcazəli axtarış və sızma qiymətləndirməsi | `retrieval/*.py`, `eval/access_eval.py` | 0,5 | Modellər | #5, #10, #13 |
| #25 | `/summarize` endpoint-i | `app/summarize.py` (router, D qoşur) | 0,5 | Məhsul | #18 (C) |

Öz işin 9,0 gün + ortaq iş 4,75 gün (75 sual + 10 tələ sualı, paperdə Experimental Setup və Results,
3–4 slayd, contribution bəyanatı). Sənin PR-larını **C** yoxlayır, sən **A**-nın PR-larını yoxlayırsan.

### 4. İnterfeyslər

| Alırsan | Kimdən |
|---|---|
| `messages.jsonl`, parçalar | A (#1), C (#4) |
| Qruplar və zəncirlər | C (#2) |
| L1–L4 etiketləri, dondurulmuş bölgü | A (#3, #11) |
| `EvalItem` sual faylları və validator | D (#8), hamı (#10) |

| Verirsən | Kimə |
|---|---|
| `retrieval/components.py`-da qeydə alınmış `bm25s`, `dense`, `hybrid` retriever-ləri və `m2_text`, `m2_time` reranker-ləri | pipeline, A-nın ablation-u |
| Hər qrup üçün namizəd bayrağı + hissələr üzrə sıralanmış siyahılar | A (bölgü), sual yazanlar |
| `eval/metrics.py`, `eval/stats.py` | A (ablation), hamı |
| M1 / M2 checkpoint-ləri, kodlanmış korpus, encoder hash-i olan manifest | D (ONNX), indeks |

### 5. İş planı

1. **#5 Baseline-lar.** Parçalar üzərində `bm25s`; `BAAI/bge-base-en-v1.5` zero-shot, FAISS flat
   inner-product indeksi ilə; k = 60 ilə RRF; parça balları məktuba max ilə toplanır. Hər birini qeydə
   al (`bm25s`, `dense`, `hybrid`), `configs/dev.yaml`-da seç, contract testlərini işlət. CPU-da axtarış
   gecikməsini yaz.
2. **#9 Namizədlər.** Bütün qruplarda, bölgüdən əvvəl: sonrakı məktubunda dəyişiklik siqnalı və ya
   fərqli məbləğ, tarix, faiz olan eyni qrup cütləri; təkrarlanan hesabat mövzularını süz. A üçün hər
   qrupa bayraq, bölgüdən sonra val və test üçün sıralanmış siyahılar çıxar. 50 nümunədə dəqiqliyi
   qiymətləndir. `scripts/audit_enron.py`-dan başla.
3. **#13 Metrikalar.** `relevant_ids()` üzrə Recall@1/5/10 və MRR@10; `EvalItem.gold()`, `stale_ids()`,
   `future_ids()`-dən TA@1, Stale@1, Future@1; "dəyişib" bayrağının precision/recall/F1-i; imtina və
   yanlış imtina payları; paired bootstrap (10 000) və McNemar. Əl ilə hesablanmış nümunələrlə test et.
4. **#14 M1.** `CachedMultipleNegativesRankingLoss` ilə kontrastiv fine-tune (effektiv batch 512,
   mini-batch 64), no-duplicates sampler, L1/L2/L3-dən proporsional seçim, hard negative-lər BM25-dən
   **yalnız başqa qruplardan**, 1–2 epoxa, bf16. Əvvəl 200 cütü overfit et. Üç seed. Korpusu kodla,
   encoder hash-ini manifestə yaz.
5. **#15 M2.** Cross-encoder `BAAI/bge-reranker-base` (ehtiyat MiniLM-L-12), BCE, 1 müsbət : 7 mənfi
   (B2 ilə tapılır), 256 token. Eyni data ilə iki variant: `m2_text` (tarixsiz) və `m2_time` (tarix
   sözlə: `[ref: Mar–May 2000] [doc: 15 Jun 2000, after ref, 1–4 weeks]`). Hərəsi üç seed.
6. **#33 İcazə.** Real retriever-lər yalnız icazəli məktubları qiymətləndirir: flat indeksdə və BM25
   ballarında boolean maska. Komandanın yazdığı 40 tələ sualını topla, hər test sualını hər persona
   kimi təkrar ver; sızma payını, düzgün imtinanı və rəhbər üçün keyfiyyət dəyişməsini yaz.
7. **#25 `/summarize`.** `app/summarize.py`-da yüklənmiş iclas parçasına M3-ü çağıran FastAPI router;
   D onu `api.py`-a qoşur.

### 6. Mütləq qərarlar

1. **Süzgəc sıralamadan əvvəldir.** Retriever-lər yalnız icazəli məktubları qiymətləndirir. Top-k-nı
   sonradan süzmək qadağandır: məhdud istifadəçiyə nəticə az qalır və sızma riski yaranır.
2. **`rank_bm25` yox, `bm25s`** (birincisi hər sorğu sözü üçün bütün sənədləri Python dövrü ilə keçir).
3. **M1 heç vaxt eyni qrupun məktublarını mənfi nümunə kimi götürmür.** Birinci mərhələ qərarın bütün
   versiyalarını tapmalıdır; aralarında seçim ikinci mərhələnin işidir.
4. **Yalnız train qruplarında öyrət,** yalnız dev-də tənzimlə; son qaçışa qədər test rəqəmlərinə baxma.
5. **`m2_text` və `m2_time` eyni data ilə öyrədilir;** yeganə fərq zaman tokenləridir. Bu kontrol
   olmadan "tarix kömək edir" demək olmaz.
6. **Tarix xam rəqəm kimi yox, sözlə yazılır** (tokenizer rəqəmləri təsadüfi hissələrə bölür).
7. **Metrikalar `EvalItem.gold()`, `stale_ids()`, `future_ids()`-dən istifadə edir;** "düzgün versiya"
   başqa heç yerdə yenidən yazılmır.
8. **Skript təklif edir, insan qərar verir.** İnsan mənbə məktubla
   yoxlamadan heç bir namizəd suala çevrilmir.
9. **Sorğu encoder-i indeksin encoder-i ilə eyni olmalıdır;** manifest hash-i saxlayır, M1 dəyişəndə
   korpus yenidən kodlanır.
10. **Hər run-ın** config faylı, seed-i və `runs/`-a eksport olunmuş metrikaları var; checkpoint-lər git-ə getmir.

### 7. Mütləq yoxlamalar

- [ ] Hər yeni retriever/reranker `tests/test_contracts.py`-dan keçir (yalnız icazəli, sıralı, eyni dəst).
- [ ] B0–B2-nin dev rəqəmləri M1 öyrədilməyə başlamazdan **əvvəl** yazılıb.
- [ ] Hər öyrətmə skripti tam qaçışdan əvvəl kiçik alt-dəsti (~200 cüt) overfit edir.
- [ ] Run-lar checkpoint-dən davam etdirilə bilir; GPU vaxtı komanda növbəsində ayrılıb.
- [ ] Metrikalar əl ilə hesablanmış nümunələrlə, o cümlədən "dəyişib" sualı ilə test olunub.
- [ ] A bölgünü işlətməzdən əvvəl bayraq faylı hazırdır; 50 nümunədə dəqiqlik DATA.md-dədir.
- [ ] M2 gecikməsi yoxlanıb: CPU-da ≤30 namizəd × 256 token ~200 ms-ə sığır, yoxsa MiniLM.
- [ ] Tələ suallarında və persona təkrarlarında sızma 0-dır.

### 8. Göstərdiyin rəqəmlər

Dev və test: B0, B1, B2, M1 (3 seed) üçün Recall@k, MRR@10; m2_text və m2_time üçün TA@1, Stale@1;
paired CI-larla H1 və H2a hökmləri; sızma cədvəli; axtarış gecikməsi. Paper: Experimental Setup
(öyrətmə detalları) və Results.

### 9. Risklər və ehtiyat yolları

| Risk | Ehtiyat yolu |
|---|---|
| M1 dev-də B1-i keçmir | H1 rədd edilmiş kimi yazılır; məhsulda B2 hibrid qalır |
| m2_time dev-də m2_text-dən yaxşı deyil | Məhsul m2_text + resolver ilə gedir; H2a mənfi nəticə kimi yazılır |
| bge-reranker-base CPU-da yavaşdır | `cross-encoder/ms-marco-MiniLM-L-12-v2`-yə keç, fərqi yaz |
| GPU vaxtı qaçışın ortasında bitir | Son checkpoint-dən davam et |

### 10. Hazır sayılır, əgər

Baseline-lar, M1 və M2-nin hər iki variantı öyrədilib, qeydə alınıb, test olunub və dev-də 3 seed ilə
ölçülüb; metrikalara bütün komanda etibar edir; sızma 0-dır.

### 11. Müdafiə: bu suallara cavab verə bilməlisən

- Hard negative-lər niyə yalnız başqa qruplardan götürülür? *Eyni qrupun məktubları cavabın başqa
  versiyalarıdır; onları itələmək reranker və resolver-in görməli olduğunu gizlədər.*
- Zaman tokenləri kömək etdimi, bunu necə bilirsən? *Eyni data ilə m2_time və m2_text, Stale@1 üzrə paired CI.*
- Niyə əvvəl bi-encoder, sonra cross-encoder? *Bütün korpusda sürət, 30 namizəddə dəqiqlik.*
- Sızma olmadığına necə zəmanət verirsən? *Qiymətləndirmədən əvvəl icazə maskası, contract testləri,
  pipeline-ın yoxlaması, tələ suallarında 0.*

### 12. Alətlər

bm25s, sentence-transformers, faiss-cpu, transformers, torch (bf16), numpy / scipy, W&B və ya MLflow,
pytest.
