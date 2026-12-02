# İş planı: dörd rol

Bu sənəd kimin hansı faylda nə quracağını göstərir. Rolları komanda özü seçir: hər üzv bir rol götürür,
GitHub-da həmin rolun issue-larını özünə təyin edir. Arxitektura [ARCHITECTURE.md](ARCHITECTURE.md)-dədir,
iş qaydaları [CONTRIBUTING.md](../CONTRIBUTING.md)-dədir.

**Ümumi plan** (məqsəd, əhatə, zaman planı, risklər): [PLAN.md](PLAN.md).

**Hər rolun tam sənədi** (ingiliscə və Azərbaycan dilində: məqsəd, fayllar, iş planı, mütləq qərarlar,
mütləq yoxlamalar, risklər, müdafiə sualları):
[A · Data və qiymətləndirmə](roles/A-data-evaluation.md) ·
[B · Axtarış](roles/B-retrieval.md) ·
[C · Yaddaş və cavab](roles/C-memory-answers.md) ·
[D · Məhsul](roles/D-product.md)

## Başlanğıc nöqtəsi: sistem artıq uçdan-uca işləyir

`make dev` bütün pipeline-ı kiçik test korpusu üzərində qaldırır (`http://localhost:8000/docs`).
Hər mərhələnin sadə, işləyən versiyası var. Hər rol öz mərhələsini öz faylında əvəz edir, başqasını
gözləmir:

| Mərhələ | İnterfeys (`pipeline.py`) | İndiki versiya | Əvəz edən | Rol |
|---|---|---|---|---|
| Sualın planı | `Planner` | `fixed_clock` | `calendar` (#6) | D |
| Axtarış | `Retriever` | `token_overlap` | `bm25s`, `dense`, `hybrid` (#5, #14) | B |
| Qraf genişlənməsi | `Expander` | `none` | `graph` (#17) | C |
| Yenidən sıralama | `Reranker` | `none` | `m2_text`, `m2_time` (#15) | B |
| Zaman həlledicisi | `Resolver` | `top1` | `temporal` (#16) | C |
| Cavab | `Answerer` | `extractive` | `zero_shot`, `m3` (#7, #18) | C |
| İcazə | `access.py` | hazırdır | metadata (#32), qoruma testləri (#33, #34) | hamı |

Qayda: yeni implementasiya **öz modulunun** `components.py` faylında `@register(...)` ilə qeydə alınır və
config-də adı ilə seçilir. `tests/test_contracts.py` onu avtomatik yoxlayır, icazə qaydası da daxil.
Başqa modulun faylına toxunulmur, ona görə paralel PR-lar toqquşmur.

## Yük: hər kəsə bərabər

| Rol | Öz işi | Ortaq iş | Cəmi |
|---|---:|---:|---:|
| A · Data və qiymətləndirmə | 9,0 | 4,75 | 13,75 iş günü |
| B · Axtarış | 9,0 | 4,75 | 13,75 iş günü |
| C · Yaddaş və cavab | 9,0 | 4,75 | 13,75 iş günü |
| D · Məhsul | 9,0 | 4,75 | 13,75 iş günü |

1 iş günü ≈ 6 saat. Qiymətlər təxminidir, hər mərhələnin sonunda faktiki vaxtla yenilənir.

---

## A · Data və qiymətləndirmə

**Missiya.** Korpusu etibarlı təmələ çevirir, bölgünü dondurur, təlim etiketlərini qurur, sonda
nəticələrin dürüst ölçülməsinə cavabdehdir.

| # | Tapşırıq | Fayllar | İş günü |
|---|---|---|---:|
| #1 | Enron qutularını oxumaq, təmizləmək, `messages.jsonl` yazmaq | `ingest/enron.py` (var), `ingest/clean.py`, `ingest/build_messages.py` | 2,0 |
| #32 | İcazə metadatası: şöbələr, görünürlük, demo personaları | `configs/org.yaml`, `ingest/build_messages.py` | 0,5 |
| #3 | Stratifikasiyalı qrup bölgüsü | `ingest/split.py` → `splits/enron_groups.csv.gz` | 0,5 |
| #11 | L1–L4 təlim etiketləri (yalnız train qrupları) | `labels/qa_pairs.py`, `labels/subject_body.py`, `labels/temporal.py` | 1,5 |
| #19 | Ablation cədvəli və `make reproduce` | `eval/ablation.py`, `configs/ablation/*.yaml`, `Makefile` | 1,5 |
| #20 | Səhv analizi, insan qiymətləndirməsi | `eval/errors.py`, `results/errors/` | 1,5 |
| #23 | CPU benchmark və deployment qeydi | `deploy/bench_cpu.py`, `results/bench/` | 1,0 |
| #30 | Buraxılış yoxlaması, `v1.0-final` teqi | `README.md`, `runs/` | 0,5 |

- **Nə qurur:** təmizlənmiş məktub cədvəlini (`store.write_jsonl` ilə), hər məktubun `participants`,
  `departments`, `visibility` sahələrini, dondurulmuş bölgünü, etiket fayllarını, ablation icra edicisini.
- **Alətlər:** Python `email`, pandas / pyarrow, scikit-learn (`GroupShuffleSplit`), hashlib, psutil.
- **İlk addım:** `make data`, sonra seçilmiş 30 qutudan `data/interim/messages.jsonl` yazmaq;
  `configs/dev.yaml`-ın surətində `corpus.messages`-ı ona yönəldib `make dev` ilə yoxlamaq.
- **Hazır sayılır, əgər:** atılan məktubların sayları DATA.md-dədir; bölgü checksum ilə donub;
  ablation cədvəli etibar intervalları ilə `results/`-dadır.
- **PR-larını yoxlayan:** B.

## B · Axtarış

**Missiya.** Sualın aid olduğu məktubu tapan modelləri öyrədir və onların həqiqətən kömək etdiyini
ölçür: baseline-lardan M1 və M2-yə qədər.

| # | Tapşırıq | Fayllar | İş günü |
|---|---|---|---:|
| #5 | B0–B2: BM25, dense, RRF | `retrieval/bm25.py`, `retrieval/dense.py`, `retrieval/fusion.py`, `retrieval/components.py` | 1,5 |
| #9 | "Qərar dəyişib" namizədləri (bölgüdən əvvəl) | `labels/change_mining.py` | 1,5 |
| #13 | Metrikalar, paired bootstrap, McNemar | `eval/metrics.py`, `eval/stats.py` | 1,5 |
| #14 | M1 retriever, 3 seed | `retrieval/train_m1.py`, `configs/m1.yaml` | 1,5 |
| #15 | M2 reranker: `m2_text`, `m2_time`, 3 seed | `retrieval/train_m2.py`, `retrieval/rerank.py` | 2,0 |
| #33 | İcazəli axtarış və sızma qiymətləndirməsi | `retrieval/*.py` (maska), `eval/access_eval.py` | 0,5 |
| #25 | `/summarize` endpoint-i | `app/summarize.py` (FastAPI router, D `api.py`-a qoşur) | 0,5 |

- **Nə qurur:** icazəli məktublar daxilində axtaran retriever-ləri (maskalı FAISS flat indeksi,
  maskalı BM25), M1 və M2 modellərini, bütün metrikaları və statistik testləri.
- **Alətlər:** bm25s, sentence-transformers (`CachedMultipleNegativesRankingLoss`), faiss-cpu,
  transformers, numpy / scipy, W&B və ya MLflow.
- **İlk addım:** `retrieval/bm25.py`-da bm25s retriever-i yazıb `@register("retriever", "bm25s")` etmək,
  dev config-də seçmək; contract testləri keçməlidir.
- **Hazır sayılır, əgər:** B0–B3 dev-də ölçülüb; M1 və M2 üç seed ilə öyrədilib (`runs/`-da);
  sızma nisbəti 0-dır.
- **PR-larını yoxlayan:** C.

## C · Yaddaş və cavab

**Missiya.** Qərarın versiyalarını bir-birinə bağlayır, sualın vaxtı üçün düzgün versiyanı seçir,
yalnız mənbəyə əsaslanan və dəlil olmayanda "tapılmadı" deyən cavab modelini öyrədir.

| # | Tapşırıq | Fayllar | İş günü |
|---|---|---|---:|
| #2 | Cavab bağlantıları, zəncirlər, qruplar | `ingest/threads.py` (başlanğıc: `scripts/audit_enron.py`) | 2,0 |
| #4 | Parçalara bölmə (≤256 token) | `ingest/chunk.py` | 0,5 |
| #12 | QMSum və MeetingBank-dan L5, L6 | `labels/qmsum.py`, `labels/meetingbank.py` | 1,0 |
| #17 | Zaman qrafı və "əvəz etdi" kənarları | `graph/build.py`, `graph/expand.py`, `graph/components.py` | 1,5 |
| #34 | İcazəli qraf genişlənməsi, həlledici, timeline | `graph/expand.py`, `graph/resolver.py` | 0,5 |
| #16 | Zaman həlledicisi, dev-də hədlər | `graph/resolver.py` | 1,0 |
| #18 | M3: LoRA, abstain, sitat uyğunlaşdırması | `summarize/train_lora.py`, `summarize/m3.py`, `summarize/cite.py` | 2,5 |

- **Nə qurur:** zəncir və qrupları, NetworkX qrafını, yalnız icazəli qonşuları əlavə edən genişlənməni,
  as-of / current / changed qaydasını, M3 cavab modelini və cümlə-mənbə uyğunlaşdırmasını.
- **Alətlər:** NetworkX, transformers, peft (LoRA), datasets, llama.cpp (GGUF çevirmə D ilə birlikdə).
- **İlk addım:** `scripts/audit_enron.py`-dakı sitat uyğunlaşdırmasını `ingest/threads.py`-a köçürüb
  testləmək; paralel olaraq QMSum-dan L5 formatını qurmaq (Enron-dan asılı deyil).
- **Hazır sayılır, əgər:** 200 bağlantının və 100 "əvəz etdi" kənarının dəqiqliyi DATA.md-dədir;
  M3 üç seed ilə öyrədilib və 1.5B / 7B zero-shot ilə müqayisə olunub.
- **PR-larını yoxlayan:** D.

## D · Məhsul

**Missiya.** Sistemi hər istifadəçinin telefonunda işləyən, CPU-da sürətli və müdafiədə canlı göstərilə bilən
məhsula çevirir; komandanın sual yazma alətlərini də qurur.

| # | Tapşırıq | Fayllar | İş günü |
|---|---|---|---:|
| #6 | QueryPlan: korpus saatı, vaxt pəncərəsi, niyyət | `query/plan.py`, `query/components.py` | 1,0 |
| #7 | Real pipeline uçdan-uca, LLM xidməti, docker compose | `app/api.py`, `src/orgmemory/llm.py`, `docker-compose.yml`, `Dockerfile` | 2,0 |
| #8 | Sual formatı, annotasiya qaydaları, validator | `labels/eval_items.py`, `docs/ANNOTATION.md` | 1,0 |
| #21 | PWA: Soruş və Zaman xətti ekranları | `app/web/` | 2,5 |
| #35 | Personalar, "əlçatan mənbələr" banneri, audit log | `app/api.py`, `app/web/` | 0,5 |
| #22 | ONNX int8 və GGUF Q4, keyfiyyət ölçmə | `deploy/export_onnx.py`, `deploy/quantize.py` | 1,0 |
| #24 | Oflayn demo: HTTPS, telefon, ehtiyat video | `deploy/demo.md`, `Makefile` (`make artifacts`) | 1,0 |

- **Nə qurur:** tarix ifadələrini korpus saatına görə pəncərəyə çevirən planner-i, API-ni və SSE axınını,
  llama.cpp xidmətini və onun HTTP klientini (`llm.py`; onu işlədən `zero_shot` answerer-i C öz
  faylında qeydə alır), PWA-nı, kvantlaşdırmanı və demonu.
- **Alətlər:** dateparser, FastAPI, HTML/JS (və ya React + Vite), onnxruntime / optimum, llama.cpp,
  Docker, cloudflared.
- **İlk addım:** `make dev`-ə qarşı PWA-nın Soruş ekranını qurmaq (persona seçimi ilə); paralel olaraq
  `query/plan.py`-da dateparser qaydaları və testləri.
- **Hazır sayılır, əgər:** bir sual real korpusda CPU-da uçdan-uca cavablanır; PWA telefonda
  quraşdırılır; demo internetsiz məşq olunub.
- **PR-larını yoxlayan:** A.

---

## Ortaq işlər

| İş | Hər üzvün payı | İş günü |
|---|---|---:|
| Dev və test sualları (#10) | 75 sual (~30 "qərar dəyişib", ~33 standart, ~12 cavabsız) + 10 icazə tələ sualı; əvvəlki rolun 15 sualını müstəqil işarələmək (κ) | 2,5 |
| Paper (#27) | öz bölmələri (aşağıda) və bütün paperin bir dəfə oxunması | 1,5 |
| Slaydlar (#28) | 3–4 slayd və onların təqdimatı | 0,5 |
| Contribution report (#29) | öz bəyanatı | 0,25 |

| Rol | Paper bölmələri | Slaydlarda |
|---|---|---|
| A | Introduction, Data | problem və data |
| B | Experimental Setup, Results | modellər və nəticələr |
| C | Method (qraf, həlledici, M3), Related Work | zaman məntiqi və cavab |
| D | System və deployment qeydi, icazə modeli, Abstract, Conclusion | canlı demo |

## Kim, nə vaxt

| Rol | Data təməli | Qiymətləndirmə dəstləri | Modellər və ablation | Məhsul və deployment | Buraxılış |
|---|---|---|---|---|---|
| A | #1, #3 | #11, #32 | #19, #20 | #23 | #30 |
| B | #5, #9 | #13 | #14, #15, #33 | #25 | |
| C | #2, #4 | #12 | #16, #17, #18, #34 | | |
| D | #6, #7 | #8 | #21 (başlayır) | #21, #22, #24, #35 | |
| Hamı | | sual yazmaq (#10) | | paper | paper, slaydlar, contribution report |

Kritik yol: C #2 → B #9 → A #3 → D #8 → hamı #10. Sual yazmaq yalnız bölgü donandan sonra başlayır.

## Qaydalar

- `main` qorunur: dəyişiklik yalnız PR ilə, başqa rolun bir təsdiqi və yaşıl CI ilə gəlir.
- Yoxlama dövrü: A-nı B, B-ni C, C-ni D, D-ni A yoxlayır. Çarpaz işarələmə də eyni dövrlə gedir.
- Hər gün 15 dəqiqə: dünən nə bitdi, bu gün nə edirəm, nə mane olur.
- GPU: bölmənin ortaq slice-ı; əsas istifadəçilər B və C-dir; run-lar ortaq növbədə, checkpoint ilə.
- Mərhələ sonunda yük yoxlanır; bir gündən çox geri qalan rol tapşırığın bir hissəsini ötürür.
