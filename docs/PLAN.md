# OrgMemory · Project plan

[English](#english) · [Azərbaycanca](#azərbaycanca)

The single page that ties the project together. Details live in the linked documents.

---

## English

### 1. Goal

OrgMemory answers questions from anyone in an organisation (executive, department head or
employee) using only the e-mail, meetings and documents that person may read. Every sentence cites
its source, an outdated decision is told apart from the current one, and the system runs on a CPU
behind a phone app.

**Research question.** How much do date information and a temporal document graph reduce the
outdated-decision error of retrieval-augmented answering, compared with plain RAG and with a simple
date-sorting heuristic?

### 2. Success criteria

| What | Measure | Target / rule |
|---|---|---|
| Outdated-decision error (headline) | Stale@1 on 100 "decision changed" test questions | full system below plain RAG (B2) and the heuristic (B3), paired CI excludes 0 |
| Retrieval | Recall@5, MRR@10 | H1: fine-tuned M1 beats zero-shot by ≥5 points, CI above 0 |
| Temporal correctness | TA@1 | H2a/H2b/H2c verdicts as fixed in ARCHITECTURE §7.4 |
| No loss elsewhere | ΔRecall@5 on standard questions | CI lower bound > −2 |
| Hallucination | share of answers with an unsupported claim | H3: LoRA below zero-shot 1.5B, CI excludes 0 |
| Refusal | refusal on unanswerable / false refusal on answerable | reported, tuned on dev |
| Access | leak rate on 40 traps and persona re-runs | **0** |
| Product | p95 retrieval, time to first token, full answer on CPU | ≈ 0.4 s, ≤ 3 s, ≤ 8 s (measured, not promised) |

A hypothesis that fails is reported as a result. Every outcome already has a verdict.

### 3. Scope

| Tier | Content |
|---|---|
| **P0 · must** | ingest, threads, stratified split; baselines B0–B3; dev and test question sets; M1; M2 (with and without time); resolver; graph; M3; access control; evaluation and ablation; Docker on CPU; PWA with Ask and Timeline; offline demo |
| **P1 · should** | `/summarize`; human faithfulness evaluation; error analysis |
| **P2 · only if ahead** | commitments, daily digest, `/ingest`, MeetingBank tenant with temporal questions, Azerbaijani questions |
| **Out** | ICSI and EmailSum, spaCy NER, a 3B model, Gemini or any external API, auto-retraining |

### 4. Deliverables and how they are graded

| Brief criterion | Weight | What earns it here | Owner |
|---|---:|---|---|
| Problem choice and research | 10% | real problem, sharp question, research memo, related work | all, C writes Related Work |
| Technical execution | 25% | three trained models, graph, resolver, access control, working pipeline | B, C, D |
| Experimental rigour | 20% | fair baselines (B3), controls (m2_text), group split, dev/test discipline, 3 seeds, paired statistics, tracked runs | A, B |
| Track-specific quality | 10% | live demo on a phone, deployment note (latency, size, memory, cost) | D, A |
| Paper (IEEE) | 15% | every claim backed by a table or figure, AI use disclosed | all |
| Presentation | 8% | 15 minutes, figure-driven | all |
| Defence (individual) | 12% | each member explains any part | all |

Bonus: a polished live demo and reproducible CI (both planned). Automatic deductions to avoid:
non-reproducible headline, test-set leakage or tuning on test, template text in the paper, missing
slides or contribution report, GPU time outside the allocation.

Submission (18 Dec 23:59): `report/report.pdf`, `presentation/presentation.pdf` on Moodle; tagged
repository `v1.0-final` linked from the abstract; `contribution_report.pdf` in the repository root.

### 5. Timeline

Rows in the same step run in parallel; → means "after".

| Step | Dates | A · Data and evaluation | B · Retrieval | C · Memory and answers | D · Product | Everyone |
|---|---|---|---|---|---|---|
| 0 | 2 Dec | — | — | — | — | access, clone, `make setup/test/dev`, read the guides |
| 1 · Data foundation | 2–3 Dec | #1 ingest, #32 access metadata → #3 split | #5 baselines → #9 candidates (after #2) | #12 L5/L6 · #2 threads, #4 chunks (after #1) | #6 QueryPlan, #7 end to end, #8 question format | — |
| 2 · Evaluation sets | 3–5 Dec | #11 labels | #13 metrics, B0–B2 on dev | #18 M3 starts | #21 PWA starts | **#10** 75 questions + 10 traps each, 15 cross-labels |
| 3 · Models and ablation | 6–10 Dec | #19 ablation runner → final run on test, once | #14 M1 → #15 M2 → #33 access eval | #17 graph, #34 access, #16 resolver, #18 M3 | #21 PWA, #35 personas | — |
| 4 · Product and deployment | 11–14 Dec | #20 errors, #23 benchmark | #25 `/summarize` | GGUF with D | #22 quantisation, #24 offline demo, video | paper drafts |
| 5 · Release | 15–18 Dec | #30 clean-clone reproduce, tag | fixes | fixes | rehearsal | #27 paper, #28 slides, #29 contribution report |
| 6 · Defence | 19–20 Dec | — | — | — | — | rehearsal, defence |

**Critical path:** A #1 → C #2 → B #9 → A #3 → (D #8) → everyone #10. No question is written
before the split is frozen.

**Gates:** each milestone closes only when its acceptance condition holds (GitHub milestone
descriptions). Step 1: split frozen and one question answered end to end. Step 2: question sets frozen
with κ. Step 3: ablation table with verdicts. Step 4: offline demo and video. Step 5: tag pushed.

### 6. Risks and decision rules

| If | Then |
|---|---|
| The critical path slips by a day | the others pause their own work and help; questions start on 3 Dec at the latest |
| Fewer than 400 candidate groups in test | extend to the top-50 mailboxes before the split freezes |
| M1 cannot overfit a small subset by 5 Dec | drop P2 entirely |
| m2_time no better than m2_text on dev | product ships m2_text + resolver; H2a reported as negative |
| M3 does not fit the GPU slot | shorter sequences, gradient checkpointing; 7B only zero-shot |
| CPU latency above target | fewer chunks, MiniLM reranker, streaming; report real numbers |
| Venue network fails at the defence | phone hotspot; else browser device mode and the recorded video |
| A member falls behind by more than a day | tasks are re-assigned at the next milestone check |

### 7. Working rules

- `main` is protected: every change through a PR, one approval from another role, green CI.
- Review cycle: B reviews A, C reviews B, D reviews C, A reviews D.
- Daily 15-minute check-in: done, next, blocked.
- GPU: the section's shared slice on the MLOps schedule; B and C are the main users; every run
  checkpointed; never outside the allocation.
- The test set is frozen at step 2 and run once at step 3.
- No generated data anywhere; AI assistance disclosed in the paper.

### 8. Where the details are

| Topic | Document |
|---|---|
| Setup and first run | [README.md](../README.md) (Quickstart) |
| System design, evaluation protocol, decision log | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Who owns which files | [WORKPLAN.md](WORKPLAN.md) |
| Each role in depth (decisions, checks, defence) | [roles/](roles/) |
| Data sources, audit, splits, question sets | [DATA.md](../DATA.md) |
| Contribution workflow | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| Progress | GitHub milestones and issues |

---

## Azərbaycanca

### 1. Məqsəd

OrgMemory təşkilatda hər kəsin (rəhbərin, şöbə müdirinin və ya işçinin) sualına yalnız həmin şəxsin
oxumağa icazəsi olan e-poçt, iclas və sənədlər əsasında cavab verir. Hər cümləyə mənbə göstərir,
köhnəlmiş qərarı cari qərardan ayırır və telefon tətbiqinin arxasında CPU-da işləyir.

**Elmi sual.** Tarix məlumatı və zaman qrafı "köhnəlmiş qərar" səhvini adi RAG-a və sadə "tarixə görə
sırala" heuristikasına nisbətən nə qədər azaldır?

### 2. Uğur meyarları

| Nə | Ölçü | Hədəf / qayda |
|---|---|---|
| Köhnəlmiş qərar səhvi (əsas) | 100 "qərar dəyişib" test sualında Stale@1 | tam sistem adi RAG-dan (B2) və heuristikadan (B3) aşağıdır, paired CI 0-ı əhatə etmir |
| Axtarış | Recall@5, MRR@10 | H1: fine-tune olunmuş M1 zero-shot-dan ≥5 bal yaxşıdır, CI 0-dan yuxarıdır |
| Zaman düzgünlüyü | TA@1 | H2a/H2b/H2c hökmləri ARCHITECTURE §7.4-dəki kimi |
| Başqa yerdə itki olmaması | standart suallarda ΔRecall@5 | CI-ın aşağı sərhədi > −2 |
| Uydurma | dəstəksiz iddialı cavabların payı | H3: LoRA zero-shot 1.5B-dən aşağıdır, CI 0-ı əhatə etmir |
| İmtina | cavabsız suallarda imtina / cavablılarda yanlış imtina | yazılır, dev-də tənzimlənir |
| İcazə | 40 tələ sualında və persona təkrarlarında sızma | **0** |
| Məhsul | CPU-da axtarış p95, ilk token, tam cavab | ≈ 0,4 s, ≤ 3 s, ≤ 8 s (ölçülür, vəd edilmir) |

Təsdiqlənməyən hipotez də nəticə kimi yazılır. Hər nəticənin hökmü əvvəlcədən müəyyəndir.

### 3. Əhatə

| Səviyyə | Məzmun |
|---|---|
| **P0 · mütləq** | ingest, zəncirlər, stratifikasiyalı bölgü; B0–B3 baseline-ları; dev və test sual dəstləri; M1; M2 (tarixli və tarixsiz); həlledici; qraf; M3; icazə nəzarəti; qiymətləndirmə və ablation; CPU-da Docker; Soruş və Zaman xətti ekranlı PWA; oflayn demo |
| **P1 · arzuolunan** | `/summarize`; insan sadiqlik qiymətləndirməsi; səhv analizi |
| **P2 · yalnız vaxt qalsa** | öhdəliklər, gündəlik icmal, `/ingest`, zaman sualları ilə MeetingBank tenant-ı, Azərbaycan dilində suallar |
| **Çıxarılıb** | ICSI və EmailSum, spaCy NER, 3B model, Gemini və ya istənilən xarici API, avtomatik yenidən öyrətmə |

### 4. Təhvil veriləcəklər və necə qiymətləndirilir

| Brief meyarı | Çəki | Burada nə bal qazandırır | Kim |
|---|---:|---|---|
| Problem seçimi və tədqiqat | 10% | real problem, kəskin sual, research memo, əlaqəli işlər | hamı, Related Work-u C yazır |
| Texniki icra | 25% | öyrədilmiş üç model, qraf, həlledici, icazə nəzarəti, işləyən pipeline | B, C, D |
| Eksperiment ciddiliyi | 20% | ədalətli baseline-lar (B3), kontrollar (m2_text), qrup bölgüsü, dev/test intizamı, 3 seed, paired statistika, izlənən run-lar | A, B |
| Track-a xas keyfiyyət | 10% | telefonda canlı demo, deployment qeydi (gecikmə, ölçü, yaddaş, xərc) | D, A |
| Paper (IEEE) | 15% | hər iddia cədvəl və ya qrafiklə dəstəklənir, AI istifadəsi açıqlanır | hamı |
| Təqdimat | 8% | 15 dəqiqə, qrafiklərə əsaslanan | hamı |
| Müdafiə (fərdi) | 12% | hər üzv istənilən hissəni izah edir | hamı |

Bonus: cilalanmış canlı demo və təkrarlana bilən CI (ikisi də planlaşdırılıb). Qaçınılmalı avtomatik
bal kəsilmələri: təkrarlanmayan əsas nəticə, test sızması və ya test üzərində tənzimləmə, paperdə
şablon mətn, slaydların və ya contribution report-un olmaması, ayrılmış vaxtdan kənar GPU istifadəsi.

Təhvil (18 dek 23:59): Moodle-a `report/report.pdf` və `presentation/presentation.pdf`; abstract-dan
link verilən `v1.0-final` teqli repo; repo kökündə `contribution_report.pdf`.

### 5. Zaman planı

Eyni addımdakı sütunlar paralel gedir; → "sonra" deməkdir.

| Addım | Tarix | A · Data və qiymətləndirmə | B · Axtarış | C · Yaddaş və cavab | D · Məhsul | Hamı |
|---|---|---|---|---|---|---|
| 0 | 2 dek | — | — | — | — | giriş, klon, `make setup/test/dev`, sənədləri oxumaq |
| 1 · Data təməli | 2–3 dek | #1 ingest, #32 icazə metadatası → #3 bölgü | #5 baseline-lar → #9 namizədlər (#2-dən sonra) | #12 L5/L6 · #2 zəncirlər, #4 parçalar (#1-dən sonra) | #6 QueryPlan, #7 uçdan-uca, #8 sual formatı | — |
| 2 · Qiymətləndirmə dəstləri | 3–5 dek | #11 etiketlər | #13 metrikalar, B0–B2 dev-də | #18 M3 başlayır | #21 PWA başlayır | **#10** hərəyə 75 sual + 10 tələ, 15 çarpaz işarələmə |
| 3 · Modellər və ablation | 6–10 dek | #19 ablation skripti → test-də bir dəfə son qaçış | #14 M1 → #15 M2 → #33 icazə qiymətləndirməsi | #17 qraf, #34 icazə, #16 həlledici, #18 M3 | #21 PWA, #35 personalar | — |
| 4 · Məhsul və deployment | 11–14 dek | #20 səhvlər, #23 benchmark | #25 `/summarize` | D ilə GGUF | #22 kvantlaşdırma, #24 oflayn demo, video | paper qaralamaları |
| 5 · Buraxılış | 15–18 dek | #30 təmiz klondan təkrar, teq | düzəlişlər | düzəlişlər | məşq | #27 paper, #28 slaydlar, #29 contribution report |
| 6 · Müdafiə | 19–20 dek | — | — | — | — | məşq, müdafiə |

**Kritik yol:** A #1 → C #2 → B #9 → A #3 → (D #8) → hamı #10. Bölgü donmadan heç bir sual yazılmır.

**Qəbul şərtləri:** hər mərhələ yalnız onun şərti ödənəndə bağlanır (GitHub milestone təsvirləri).
Addım 1: bölgü donub və bir sual uçdan-uca cavab alır. Addım 2: sual dəstləri κ ilə donub. Addım 3:
hökmlü ablation cədvəli. Addım 4: oflayn demo və video. Addım 5: teq vurulub.

### 6. Risklər və qərar qaydaları

| Əgər | Onda |
|---|---|
| Kritik yol bir gün gecikir | digərləri öz işini saxlayıb kömək edir; suallar ən gec 3 dekabrda başlayır |
| Test hissəsində 400-dən az namizəd qrup | bölgü donmadan əvvəl top-50 qutuya genişlənmək |
| M1 5 dekabra qədər kiçik alt-dəsti overfit edə bilmir | P2 tamamilə çıxarılır |
| m2_time dev-də m2_text-dən yaxşı deyil | məhsul m2_text + həlledici ilə gedir; H2a mənfi nəticə kimi yazılır |
| M3 GPU vaxtına sığmır | qısa ardıcıllıq, gradient checkpointing; 7B yalnız zero-shot |
| CPU gecikməsi hədəfdən yuxarıdır | az parça, MiniLM reranker, axın; real rəqəmlər yazılır |
| Müdafiədə zalın şəbəkəsi işləmir | telefonun hotspot-u; olmasa brauzerdə device mode və yazılmış video |
| Bir üzv bir gündən çox geri qalır | növbəti mərhələ yoxlamasında tapşırıqlar yenidən bölünür |

### 7. İş qaydaları

- `main` qorunur: hər dəyişiklik PR ilə, başqa rolun bir təsdiqi və yaşıl CI ilə.
- Yoxlama dövrü: A-nı B, B-ni C, C-ni D, D-ni A yoxlayır.
- Gündəlik 15 dəqiqə: nə bitdi, nə gəlir, nə mane olur.
- GPU: MLOps cədvəli ilə bölmənin ortaq slice-ı; əsas istifadəçilər B və C; hər run checkpoint ilə;
  heç vaxt ayrılmış vaxtdan kənar.
- Test dəsti 2-ci addımda donur və 3-cü addımda bir dəfə işlədilir.
- Generasiya olunmuş data və etiket yoxdur; LLM ilə yazılmış sual qaralamaları işarələnir və insan
  tərəfindən yoxlanır; AI köməyi paperdə açıqlanır.

### 8. Detallar harada

| Mövzu | Sənəd |
|---|---|
| Quraşdırma və ilk işə salma | [README.md](../README.md) (Quickstart) |
| Sistem dizaynı, qiymətləndirmə protokolu, qərarlar jurnalı | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Kim hansı fayllara sahibdir | [WORKPLAN.md](WORKPLAN.md) |
| Hər rol ətraflı (qərarlar, yoxlamalar, müdafiə) | [roles/](roles/) |
| Data mənbələri, yoxlama, bölgü, sual dəstləri | [DATA.md](../DATA.md) |
| Töhfə qaydaları | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| İrəliləyiş | GitHub milestone-ları və issue-lar |
