# Role D · Product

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

You turn the models into a product that works in the room: on a phone, on a CPU, without internet,
showing the same question answered differently for the executive and for an employee. The brief
grades Track 3 on a working demo and a deployment note; that grade is in your hands. You also build
the tools the whole team uses to write questions, so the test set's quality starts with you.

### 3. What you own

| # | Task | Files | Days | Milestone | Depends on |
|---|---|---|---:|---|---|
| #6 | QueryPlan: corpus clock, time window, intent | `query/plan.py`, `query/components.py` | 1.0 | Data foundation | — |
| #7 | Real pipeline end to end, LLM service, docker compose | `app/api.py`, `src/orgmemory/llm.py`, `docker-compose.yml`, `Dockerfile` | 2.0 | Data foundation | #5 (B), #6 |
| #8 | Question format, annotation guidelines, validator | `labels/eval_items.py`, `docs/ANNOTATION.md`, CI | 1.0 | Evaluation sets | #3 (A) |
| #21 | PWA: Ask and Timeline screens, streaming, change banner | `app/web/` | 2.5 | Product (starts earlier) | #7 |
| #35 | Personas, "accessible sources" banner, audit log | `app/api.py`, `app/web/` | 0.5 | Product | #21 |
| #22 | ONNX int8 and GGUF Q4, quality of the deployed system | `deploy/export_onnx.py`, `deploy/quantize.py` | 1.0 | Product | #14, #15 (B), #18 (C) |
| #24 | Offline demo: HTTPS on the phone, backup video | `deploy/demo.md`, `Makefile` (`make artifacts`) | 1.0 | Product | #21, #22 |

Own work 9.0 days + shared work 4.75 days (75 questions + 10 trap questions, paper sections System
and deployment, access model, Abstract, Conclusion; 3–4 slides incl. the live demo; contribution
statement). Your PRs are reviewed by **A**; you review **C**.

### 4. Interfaces

| You consume | From |
|---|---|
| The pipeline (`pipeline.py`) and every registered stage | everyone |
| M1 / M2 checkpoints | B |
| M3 merged model | C |
| Real corpus and personas (`configs/org.yaml`) | A (#1, #32) |
| Timeline data (resolver chain) | C |

| You produce | For |
|---|---|
| Planner `calendar` | the pipeline |
| `/ask` (SSE), `/timeline`, `/health`, `/ready`, `/personas` | the PWA, the demo |
| `llm.py` (HTTP client of the llama.cpp server) | C (`zero_shot`, `m3` answerers) |
| `EvalItem` JSONL format, validator, annotation guidelines | everyone writing questions |
| ONNX / GGUF artifacts, `make artifacts`, demo setup | A (benchmark), the defence |

### 5. Build plan

1. **#6 QueryPlan.** dateparser with `RELATIVE_BASE = corpus.now`; `get_date_data().period` turns
   "March 2000" into a month window; small rules for seasons, quarters, years; no date → [now, now].
   Intent: as_of (a past window), current (no window, or "still / now / current"), history
   ("timeline", "how did … change"). Register as `calendar`. Tests for every rule.
2. **#7 End to end.** Run the llama.cpp server as its own container (`ghcr.io/ggml-org/llama.cpp:server`);
   write `llm.py` (prompt in, streamed tokens out). `docker compose up` starts `api` + `llm`, mounting
   `artifacts/` read-only. `/ask` sends sources and the resolution first, then streams the answer (SSE).
   `/ready` checks the manifest (query encoder = index encoder).
3. **#8 Question format.** JSONL for `schemas.EvalItem`; guidelines (question types, windows, intents,
   recording every version, unanswerable items, trap questions, writing without looking at system
   outputs); validator (doc_ids exist, dates match, item comes from the right split, gold derivable)
   running in CI. Must be ready **before** anyone writes a question.
4. **#21 PWA.** Start now against `make dev`. Ask screen: question box, sources with dates and
   "current / superseded" pills, "decision changed" banner, streamed answer. Timeline screen from the
   resolver chain. Installable (manifest + service worker). Mock-up: `docs/mockup.html`.
5. **#35 Access in the product.** Persona switch (X-Persona header); "based on the sources you can
   access" banner when `scope = accessible`; audit log file (user, role, found, cited; no question
   text by default); demo script: one question, three personas.
6. **#22 Quantisation.** M1 and M2 → ONNX int8 (optimum / onnxruntime); M3 merged → GGUF Q4_K_M.
   Evaluate ablation row 10q against full precision with A and report the difference.
7. **#24 Demo.** `make artifacts` downloads models and indexes with checksums; the demo runs offline.
   Phone over HTTPS (cloudflared tunnel or hotspot with a local CA); backup: browser in device mode and
   a recorded video. Full rehearsal without internet.

### Current status (19 Dec 2026)

GitHub marks #7, #21, #22, #24 and #26 closed. The merged work and repository evidence show:

- **#7 and #21 — implemented:** API/LLM deployment and the Ask/Timeline PWA are present in the
  `src/orgmemory/app/api.py`, `docker-compose.yml` and `ui/` (merged PRs #59, #71, #89, #98 and
  #101). The CPU benchmark is recorded in `results/bench/`; full-answer p95 is 39.57 seconds.
  `/ask` returns JSON; streaming is provided by `/ask/stream`.
- **#22 — implementation and measurements:** ONNX int8 and GGUF Q4 artifacts and export paths are
  implemented in `src/orgmemory/deploy/` (PRs #71 and #85). Quality comparisons are recorded for
  M1/M2 on dev and M3 on L5 validation (`results/retrieval_dev/`, `DATA.md`; PRs #91 and #92). The
  deployed 10q row was not part of the locked test run.
- **#24 — demo partly rehearsed:** artifact verification and offline deployment support are
  implemented (`tests/test_deploy_offline.py`; PR #89); the issue reports a live phone demo over
  HTTPS through a tunnel. A full offline rehearsal and the backup video remain pending.
- **#26 — partly implemented:** the inbox/day digest and changes feed are in the API and UI (PR
  #101; `src/orgmemory/app/api.py`, `ui/`). Commitments, live ingest and the MeetingBank tenant were
  not built.

### 6. Mandatory decisions

1. **The corpus clock, never the machine clock.** "Last year" is relative to `corpus.now`.
2. **One `Pipeline` for API and evaluation,** built from the config. The demo runs exactly what was measured.
3. **Sources first, answer streamed.** The person asking sees evidence in ~0.4 s; the 8 s LLM budget becomes usable.
4. **Access is decided before retrieval and never in the UI.** The PWA only displays what the API returns.
5. **A refusal looks like "not found".** The UI never says "you have no access to X".
6. **Questions and answers are in English,** the interface in Azerbaijani (bge-base-en is English-only).
7. **The LLM runs in its own llama.cpp container;** llama-cpp-python is not compiled into the API image.
8. **The demo needs no internet:** artifacts with checksums, `/ready` refuses a mismatched index.
9. **The quality of the quantised models is measured and reported,** not assumed.
10. **The question format and validator exist before the first question is written.**

### 7. Mandatory checks

- [ ] Planner tests: "last year", "in March 2000", "spring 2000", "Q2 2001", "still valid",
      "how did it change", no date.
- [ ] A question is answered end to end on the real corpus on a CPU-only machine.
- [ ] The validator rejects a broken item (unknown doc_id, wrong split, missing versions) in CI.
- [ ] API tests: unknown persona → 401; executive vs employee on a trap question; refusal identical
      to "not found".
- [ ] PWA installs on a phone over HTTPS; works with the laptop offline.
- [ ] ONNX / GGUF quality difference vs full precision is reported (row 10q).
- [ ] Docker Desktop CPU and RAM limits written next to the latency numbers.
- [ ] Rehearsal: the three-persona demo and the backup video both work.

### 8. Numbers you report

With A: p50/p95 per stage, time to first token, model sizes, peak RAM, cost per 1,000 queries, row
10q. Paper: System and deployment note, access model, Abstract and Conclusion.

### 9. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Phone cannot reach the laptop (venue Wi-Fi) | Phone hotspot; else device mode in the browser + video |
| LLM too slow on CPU | ≤4 chunks, ≤1,024 prompt tokens, streaming; report the honest numbers |
| Models not ready in time for the PWA | Keep developing against `make dev`; swap names in the config later |
| PWA install blocked without HTTPS | cloudflared tunnel, or local CA on the phone |

### 10. Done when

On a phone, offline, the three-persona demo shows sources first, a streamed answer, the "decision
changed" banner and the timeline; the deployment numbers are measured; the question tools were ready
before the question sets.

### 11. Defence: you must be able to answer

- How does the system understand "last year"? *dateparser relative to the corpus clock; period → window.*
- Why do sources appear before the answer? *CPU decoding takes seconds; evidence arrives in ~0.4 s.*
- How much did int8 / Q4 change quality and latency? *Row 10q vs full precision, with numbers.*
- How do you stop an employee from seeing confidential data in the app? *The app never decides; the
  readable set is applied before retrieval and checked after every stage; refusals look like "not found".*

### 12. Tools

dateparser, FastAPI (SSE), HTML/JS (or React + Vite), onnxruntime / optimum, llama.cpp, Docker
Compose, cloudflared, pytest.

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

Modelləri zalda işləyən məhsula çevirirsən: telefonda, CPU-da, internetsiz, eyni suala rəhbərə və
işçiyə fərqli cavab verən sistem. Brief Track 3-ü işləyən demo və deployment qeydi ilə qiymətləndirir;
bu bal sənin əlindədir. Bütün komandanın sual yazmaq üçün istifadə etdiyi alətləri də sən qurursan,
yəni test dəstinin keyfiyyəti səndən başlayır.

### 3. Sahib olduğun işlər

| # | Tapşırıq | Fayllar | Gün | Mərhələ | Asılıdır |
|---|---|---|---:|---|---|
| #6 | QueryPlan: korpus saatı, vaxt pəncərəsi, niyyət | `query/plan.py`, `query/components.py` | 1,0 | Data təməli | — |
| #7 | Real pipeline uçdan-uca, LLM xidməti, docker compose | `app/api.py`, `src/orgmemory/llm.py`, `docker-compose.yml`, `Dockerfile` | 2,0 | Data təməli | #5 (B), #6 |
| #8 | Sual formatı, annotasiya qaydaları, validator | `labels/eval_items.py`, `docs/ANNOTATION.md`, CI | 1,0 | Qiym. dəstləri | #3 (A) |
| #21 | PWA: Soruş və Zaman xətti ekranları, axın, "dəyişib" banneri | `app/web/` | 2,5 | Məhsul (əvvəl başlayır) | #7 |
| #35 | Personalar, "əlçatan mənbələr" banneri, audit log | `app/api.py`, `app/web/` | 0,5 | Məhsul | #21 |
| #22 | ONNX int8 və GGUF Q4, deploy olunan sistemin keyfiyyəti | `deploy/export_onnx.py`, `deploy/quantize.py` | 1,0 | Məhsul | #14, #15 (B), #18 (C) |
| #24 | Oflayn demo: telefonda HTTPS, ehtiyat video | `deploy/demo.md`, `Makefile` (`make artifacts`) | 1,0 | Məhsul | #21, #22 |

Öz işin 9,0 gün + ortaq iş 4,75 gün (75 sual + 10 tələ sualı, paperdə System və deployment, icazə
modeli, Abstract, Conclusion; canlı demo daxil 3–4 slayd; contribution bəyanatı). Sənin PR-larını
**A** yoxlayır, sən **C**-nin PR-larını yoxlayırsan.

### 4. İnterfeyslər

| Alırsan | Kimdən |
|---|---|
| Pipeline (`pipeline.py`) və hər qeydə alınmış mərhələ | hamıdan |
| M1 / M2 checkpoint-ləri | B |
| Birləşdirilmiş M3 modeli | C |
| Real korpus və personalar (`configs/org.yaml`) | A (#1, #32) |
| Timeline datası (həlledicinin zənciri) | C |

| Verirsən | Kimə |
|---|---|
| `calendar` planner-i | pipeline |
| `/ask` (SSE), `/timeline`, `/health`, `/ready`, `/personas` | PWA, demo |
| `llm.py` (llama.cpp server-in HTTP klienti) | C (`zero_shot`, `m3` answerer-ləri) |
| `EvalItem` JSONL formatı, validator, annotasiya qaydaları | sual yazan hər kəs |
| ONNX / GGUF artefaktları, `make artifacts`, demo qurulumu | A (benchmark), müdafiə |

### 5. İş planı

1. **#6 QueryPlan.** `RELATIVE_BASE = corpus.now` ilə dateparser; `get_date_data().period` "March 2000"-i
   ay pəncərəsinə çevirir; fəsillər, rüblər, illər üçün kiçik qaydalar; tarix yoxdursa → [now, now].
   Niyyət: as_of (keçmiş pəncərə), current (pəncərə yoxdur və ya "still / now / current"), history
   ("timeline", "how did … change"). `calendar` adı ilə qeydə al. Hər qayda üçün test.
2. **#7 Uçdan-uca.** llama.cpp server-i ayrıca konteynerdə işlət (`ghcr.io/ggml-org/llama.cpp:server`);
   `llm.py`-ı yaz (prompt girir, axınla tokenlər çıxır). `docker compose up` `api` + `llm` qaldırır,
   `artifacts/`-ı yalnız oxuma üçün qoşur. `/ask` əvvəl mənbələri və həlledicinin nəticəsini, sonra
   cavabı axınla göndərir (SSE). `/ready` manifesti yoxlayır (sorğu encoder-i = indeks encoder-i).
3. **#8 Sual formatı.** `schemas.EvalItem` üçün JSONL; qaydalar (sual növləri, pəncərələr, niyyətlər,
   hər versiyanın yazılması, cavabsız suallar, tələ sualları, sistemin cavablarına baxmadan yazmaq);
   CI-da işləyən validator (doc_id-lər var, tarixlər uyğundur, sual düzgün hissədəndir, qızıl cavab
   çıxarıla bilir). Kimsə sual yazmağa başlamazdan **əvvəl** hazır olmalıdır.
4. **#21 PWA.** İndi `make dev`-ə qarşı başla. Soruş ekranı: sual qutusu, tarixli və "cari / əvəz
   olunub" nişanlı mənbələr, "qərar dəyişib" banneri, axınla gələn cavab. Zaman xətti ekranı
   həlledicinin zəncirindən. Quraşdırıla bilən (manifest + service worker). Maket: `docs/mockup.html`.
5. **#35 Məhsulda icazə.** Persona seçimi (X-Persona başlığı); `scope = accessible` olanda "əlçatan
   mənbələrinizə görə" banneri; audit log faylı (istifadəçi, rol, tapıldı, mənbələr; sualın mətni
   default olaraq yazılmır); demo ssenarisi: bir sual, üç persona.
6. **#22 Kvantlaşdırma.** M1 və M2 → ONNX int8 (optimum / onnxruntime); birləşdirilmiş M3 → GGUF Q4_K_M.
   A ilə ablation-un 10q sətrini tam dəqiqliyə qarşı qiymətləndir və fərqi yaz.
7. **#24 Demo.** `make artifacts` modelləri və indeksləri checksum ilə endirir; demo internetsiz işləyir.
   Telefon HTTPS ilə (cloudflared tuneli və ya lokal CA ilə hotspot); ehtiyat: brauzerdə device mode
   və yazılmış video. İnternetsiz tam məşq.

### 6. Mütləq qərarlar

1. **Kompüterin saatı yox, korpus saatı.** "Keçən il" `corpus.now`-a görədir.
2. **API və qiymətləndirmə üçün bir `Pipeline`,** config-dən qurulur. Demo məhz ölçülən sistemi işlədir.
3. **Əvvəl mənbələr, sonra axınla cavab.** Soruşan şəxs dəlili ~0,4 s-də görür; LLM-in 8 s büdcəsi istifadəyə yararlı olur.
4. **İcazə axtarışdan əvvəl qərarlaşır, heç vaxt UI-da yox.** PWA yalnız API-nin qaytardığını göstərir.
5. **İmtina "tapılmadı" kimi görünür.** UI heç vaxt "X-ə girişiniz yoxdur" demir.
6. **Suallar və cavablar ingiliscədir,** interfeys Azərbaycan dilindədir (bge-base-en yalnız ingiliscədir).
7. **LLM öz llama.cpp konteynerində işləyir;** llama-cpp-python API image-inə kompilyasiya olunmur.
8. **Demo internet tələb etmir:** checksum-lı artefaktlar, `/ready` uyğunsuz indeksi rədd edir.
9. **Kvantlaşdırılmış modellərin keyfiyyəti ölçülür və yazılır,** fərz edilmir.
10. **Sual formatı və validator birinci sual yazılmazdan əvvəl mövcuddur.**

### 7. Mütləq yoxlamalar

- [ ] Planner testləri: "last year", "in March 2000", "spring 2000", "Q2 2001", "still valid",
      "how did it change", tarixsiz sual.
- [ ] Bir sual real korpusda yalnız CPU olan maşında uçdan-uca cavablanır.
- [ ] Validator CI-da qüsurlu sualı (naməlum doc_id, səhv hissə, versiyalar yoxdur) rədd edir.
- [ ] API testləri: naməlum persona → 401; tələ sualında rəhbər və işçi; imtina "tapılmadı" ilə eyni.
- [ ] PWA telefonda HTTPS ilə quraşdırılır; laptop oflayn olanda işləyir.
- [ ] ONNX / GGUF-un tam dəqiqliyə qarşı keyfiyyət fərqi yazılıb (10q sətri).
- [ ] Docker Desktop-un CPU və RAM limitləri gecikmə rəqəmlərinin yanında yazılıb.
- [ ] Məşq: üç personalı demo və ehtiyat video ikisi də işləyir.

### 8. Göstərdiyin rəqəmlər

A ilə birlikdə: hər mərhələ üçün p50/p95, ilk tokenə qədər vaxt, model ölçüləri, pik RAM, 1000
sorğunun xərci, 10q sətri. Paper: System və deployment qeydi, icazə modeli, Abstract və Conclusion.

### 9. Risklər və ehtiyat yolları

| Risk | Ehtiyat yolu |
|---|---|
| Telefon laptopa qoşula bilmir (zalın Wi-Fi-ı) | Telefonun hotspot-u; olmasa brauzerdə device mode + video |
| LLM CPU-da yavaşdır | ≤4 parça, ≤1 024 prompt tokeni, axın; real rəqəmləri dürüst yaz |
| Modellər PWA üçün vaxtında hazır deyil | `make dev` ilə işləməyə davam et; sonra config-də adları dəyiş |
| HTTPS olmadan PWA quraşdırılmır | cloudflared tuneli və ya telefonda lokal CA |

### 10. Hazır sayılır, əgər

Telefonda, oflayn, üç personalı demo əvvəl mənbələri, axınla cavabı, "qərar dəyişib" bannerini və
zaman xəttini göstərir; deployment rəqəmləri ölçülüb; sual alətləri sual dəstlərindən əvvəl hazır idi.

### 11. Müdafiə: bu suallara cavab verə bilməlisən

- Sistem "keçən il"-i necə başa düşür? *Korpus saatına görə dateparser; period → pəncərə.*
- Mənbələr niyə cavabdan əvvəl görünür? *CPU-da yazma saniyələr çəkir; dəlil ~0,4 s-də gəlir.*
- int8 / Q4 keyfiyyəti və gecikməni nə qədər dəyişdi? *10q sətri tam dəqiqliyə qarşı, rəqəmlərlə.*
- İşçinin tətbiqdə məxfi datanı görməsinin qarşısını necə alırsan? *Tətbiq qərar vermir; icazəli
  dəst axtarışdan əvvəl tətbiq olunur və hər mərhələdən sonra yoxlanır; imtina "tapılmadı" kimi görünür.*

### 12. Alətlər

dateparser, FastAPI (SSE), HTML/JS (və ya React + Vite), onnxruntime / optimum, llama.cpp, Docker
Compose, cloudflared, pytest.
