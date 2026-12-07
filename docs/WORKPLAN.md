# İş planı: dörd nəfər

Komanda dörd nəfərdir: **Eldar**, **Orxan**, **Emil**, **Qəşəm**. Hər kəsin bir rolu var. Hər şey bu
sənəddədir: kim nə edir, nə nədən asılıdır, nə paralel gedir, nə ardıcıl.

Ümumi plan: [PLAN.md](PLAN.md). Rol sənədləri (fayllar, mütləq qərarlar, yoxlamalar, müdafiə sualları):
[A](roles/A-data-evaluation.md) · [B](roles/B-retrieval.md) · [C](roles/C-memory-answers.md) ·
[D](roles/D-product.md). Arxitektura: [ARCHITECTURE.md](ARCHITECTURE.md). Data faktları:
[DATA.md](../DATA.md). Tarixlərdə fərq olsa, **bu sənəd keçərlidir**.

## 1. Kim nə edir

| Kim | Rol | Qalan issue-lar | İş günü |
|---|---|---|---:|
| Eldar | A · Data və qiymətləndirmə | #8, #32, #11, #19, #20, #23, #30 | 7,5 |
| Orxan | B · Axtarış | #5, #13, #14, #15, #33, #25 | 7,5 |
| Emil | C · Yaddaş və cavab | #4, #12, #17, #16, #34, #18 | 7,0 |
| Qəşəm | D · Məhsul | #6, #7, #21, #35, #22, #24 | 8,0 |
| Hamı | ortaq | #10 suallar, #27 paper, #28 slaydlar, #29 contribution report | hər nəfərə 5,25 |

Rol sənədlərindən bir fərq: **#8 (sual formatı və validator) D-dən A-ya keçib**. Səbəb: o, kritik
yolun başındadır və qiymətləndirmə işidir; D-nin yükü də belə bərabərləşir.

## 2. Hazır olanlar (#40)

| # | İş | Nəticə |
|---|---|---|
| #1 | Təmizləmə | 30 qutu → 111,539 mesaj, `data/interim/clean.parquet` |
| #2 | Cavab bağlantıları, thread, qrup | 68,578 qrup, `threads.parquet` |
| #9 | "Qərar dəyişib" namizədləri | 1,378 elan, `change_candidates.parquet`, `neighbours.parquet` |
| #3 | Donmuş split + guard funksiyası | `splits/enron_groups.csv.gz`; guard suallar donandan sonra işə salınır |
| #32 (yarı) | Şöbələr | `configs/org.yaml`; görünürlük və personalar qalır |

Data faylları gitignore-dadır: `make data && make clean-data && make threads && make changes && make split`
hamısını lokalda yenidən qurur.

## 3. Bütün işlər: nədən asılıdır, nəyi açır

"Başlaya bilər" = asılı olduğu hər şey hazırdır və ya stub ilə başlamaq olar. ✓ = hazırdır.

| # | İş | Kim | Nədən asılıdır | Nəyi açır | Başlaya bilər | Ən gec bitmə |
|---|---|---|---|---|---|---|
| #8 | Sual formatı, ANNOTATION.md, validator | Eldar | #3 ✓ | #10, #13 | **indi** | 9 dek |
| #32 | Görünürlük, personalar | Eldar | #1 ✓ | #10 (tələ sualları), #33, #34, #35 | **indi** | 10 dek |
| #5 | B0–B2: BM25, dense, RRF | Orxan | #4 (BM25 mesajlarla indi başlaya bilər) | #10, #11, #15, #33, #7 | **indi** | 10 dek |
| #4 | Chunking (≤256 token) | Emil | #1 ✓ | #5, #14 | **indi** | 9 dek |
| #17 | Zaman qrafı, "əvəz etdi" kənarları | Emil | #2 ✓, #9 ✓ | #16, #34 | **indi** | 12 dek |
| #12 | L5/L6 (QMSum, MeetingBank) | Emil | — | #18 | **indi** | 11 dek |
| #6 | QueryPlan, korpus saatı | Qəşəm | — | #16, #7 | **indi** | 10 dek |
| #21 | PWA: Soruş, Zaman xətti | Qəşəm | `make dev` ✓ | #35, #24 | **indi** (stub API ilə) | 15 dek |
| #13 | Metrikalar, bootstrap, McNemar | Orxan | #8 (format) | #16, #19 | #8-in formatı çıxanda | 11 dek |
| #10 | Dev və test sualları | hamı | #8, #5, #32, #3 ✓, #9 ✓ | guard, #11, #16, #19 | #8 + #5 hazır olanda | dev 12 dek, test 13 dek |
| guard | Guard-ı işə salmaq, sayları DATA.md-yə | Eldar | #10 donub | #11 | #10-dan dərhal sonra | 13 dek |
| #11 | L1–L4 etiketləri (yalnız train) | Eldar | guard, #5 (negativlər) | #14, #15 | guard-dan sonra | 13 dek |
| #7 | Real pipeline, LLM xidməti, docker | Qəşəm | #5, #6 (stub ilə əvvəl də olar) | #35, #23, #24, #25 | **indi** stub ilə, real #5-dən sonra | 14 dek |
| #16 | Zaman həlledicisi, hədlər dev-də | Emil | #17, #6, #13, dev sualları | #19, #34 | dev donanda | 14 dek |
| #14 | M1 retriever, 3 seed (GPU) | Orxan | #11, #4 | #19, #22 | #11-dən sonra | 15 dek |
| #15 | M2 reranker, 3 seed (GPU) | Orxan | #11 (L4), #5 | #19, #22 | #11-dən sonra, #14 ilə paralel | 15 dek |
| #18 | M3 LoRA, 3 seed (GPU) | Emil | #12 | #19, #22, #25 | #12-dən sonra (Enron etiketi gözləmir) | 15 dek |
| #33 | İcazəli axtarış, sızma ölçməsi | Orxan | #5, #32 | #19 | #32-dən sonra | 16 dek |
| #34 | İcazəli qraf, həlledici, timeline | Emil | #17, #16, #32 | #19 | #16-dan sonra | 16 dek |
| #35 | Personalar, banner, audit log | Qəşəm | #32, #7, #21 | #24 | #7 + #21 olanda | 16 dek |
| #25 | `/summarize` | Orxan | #7 (`llm.py`); M3 olsa daha yaxşı | #24 | #7-dən sonra | 16 dek |
| #19 | Ablation, test-də **bir dəfə** | Eldar | #13, #14, #15, #16, #18, #33, #34, test sualları | #20, #27 | bütün modellər hazır olanda | 16 dek |
| #22 | ONNX int8, GGUF Q4 | Qəşəm | #14, #15, #18 | #23, #24 | modellər hazır olanda | 16 dek |
| #20 | Səhv analizi | Eldar | #19 | #27 | #19-dan sonra | 17 dek |
| #23 | CPU benchmark | Eldar | #22, #7 | #27 | #22-dən sonra | 17 dek |
| #24 | Oflayn demo, ehtiyat video | Qəşəm | #7, #21, #22, #35 | #28 | hamısı olanda | 17 dek |
| #27 | Paper | hamı | Data/Method bölmələri **indi**, nəticələr #19-dan sonra | #30 | indi (öz bölməsi) | 17 dek |
| #28, #29 | Slaydlar, contribution report | hamı | #19, #24 | #30 | 16 dek | 17 dek |
| #30 | Buraxılış, `v1.0-final` | Eldar | hamısı | — | 18 dek | 18 dek |
| #26 | Əlavə (commitments, digest) | vaxtı olan | yalnız hər şey bitibsə | — | — | — |

## 4. Sıra: dalğalar

Bir dalğanın içindəkilər **paralel** gedir. Dalğalar **ardıcıldır**: oxlar kimin kimin çıxışını
gözlədiyini göstərir.

```mermaid
flowchart LR
  subgraph W0["Dalğa 0 · indi, 7–10 dek, hamısı paralel"]
    i8["#8 format + validator · Eldar"]
    i32["#32 personalar · Eldar"]
    i5["#5 BM25/dense · Orxan"]
    i4["#4 chunking · Emil"]
    i17["#17 qraf · Emil"]
    i12["#12 L5/L6 · Emil"]
    i6["#6 QueryPlan · Qəşəm"]
    i21["#21 PWA · Qəşəm"]
  end
  subgraph W1["Dalğa 1 · 9–13 dek"]
    i13["#13 metrikalar · Orxan"]
    i10["#10 suallar · HAMI"]
    g["guard · Eldar"]
    i11["#11 L1–L4 · Eldar"]
    i7["#7 API · Qəşəm"]
  end
  subgraph W2["Dalğa 2 · 13–15 dek, GPU"]
    i14["#14 M1 · Orxan"]
    i15["#15 M2 · Orxan"]
    i18["#18 M3 · Emil"]
    i16["#16 həlledici · Emil"]
  end
  subgraph W3["Dalğa 3 · 15–17 dek"]
    i33["#33 · Orxan"]
    i25["#25 · Orxan"]
    i34["#34 · Emil"]
    i19["#19 ablation · Eldar"]
    i22["#22 kvant · Qəşəm"]
    i35["#35 · Qəşəm"]
  end
  subgraph W4["Dalğa 4 · 17–18 dek"]
    i20["#20 · Eldar"]
    i23["#23 · Eldar"]
    i24["#24 demo · Qəşəm"]
    pap["#27–#29 paper, slaydlar · hamı"]
    i30["#30 buraxılış · Eldar"]
  end
  i4 --> i5
  i8 --> i10
  i8 --> i13
  i5 --> i10
  i32 --> i10
  i10 --> g --> i11
  i5 --> i11
  i11 --> i14
  i11 --> i15
  i12 --> i18
  i17 --> i16
  i6 --> i16
  i13 --> i16
  i10 --> i16
  i5 --> i7
  i6 --> i7
  i5 --> i33
  i32 --> i33
  i16 --> i34
  i14 --> i19
  i15 --> i19
  i16 --> i19
  i18 --> i19
  i33 --> i19
  i34 --> i19
  i14 --> i22
  i15 --> i22
  i18 --> i22
  i7 --> i35
  i21 --> i35
  i7 --> i25
  i19 --> i20
  i22 --> i23
  i7 --> i23
  i22 --> i24
  i35 --> i24
  i19 --> pap
  i24 --> pap
  pap --> i30
```

**Kritik yol** (biri gecikərsə hamı gecikir):
**#8 (Eldar) + #5 (Orxan) → #10 suallar (hamı) → guard → #11 (Eldar) → #14 / #15 (Orxan) → #19 (Eldar) → paper.**
Bu zəncirdəki işlər hər şeydən öncə gəlir. Qalanların hamısında bir neçə gün ehtiyat var.

**Boş gözləmə yoxdur:** asılı olduğu iş hazır deyilsə, stub ilə və ya asılı olmayan hissə ilə başlanır:
#21 və #7 `make dev` ilə, #18 Enron etiketlərini gözləmədən QMSum ilə, #5 chunk-lar hazır olana qədər
bütöv mesajlarla, paper-in Data və Method bölmələri indi.

## 5. Hər nəfər gün-gün

| Tarix | Eldar (A) | Orxan (B) | Emil (C) | Qəşəm (D) |
|---|---|---|---|---|
| 7–9 dek | **#8** (kritik), #32 personalar | **#5** BM25 → dense → RRF | #4, #17 | #6, #21 başlayır |
| 9–10 dek | #8 bitir; sual namizədləri (val/test vahidlərindən) | #5 dev-də; #13 başlayır | #17, #12 | #6 bitir; #7 stub ilə |
| 11–13 dek | **#10 suallar**, dev 12-də donur | **#10 suallar**, #13 bitir | **#10 suallar** | **#10 suallar** |
| 13 dek | guard + **#11** L1–L4 | GPU hazırlığı, #33 | #16 dev-də | #7 real #5 ilə |
| 13–15 dek | paper: Data bölməsi | **#14 M1 ∥ #15 M2** (GPU) | **#18 M3** (GPU), #16 | #21, #35 |
| 15–16 dek | **#19** ablation (test bir dəfə) | #33, #25 | #34 | #22 kvantlaşdırma |
| 17 dek | #20, #23, paper | paper (Setup, Results) | paper (Method) | #24 demo, paper (System) |
| 18 dek | **#30** buraxılış | yoxlama | yoxlama | demo məşqi |

## 6. Ortaq işlər

| İş | Hər nəfərin payı | İş günü |
|---|---|---:|
| #10 suallar | 75 sual (~33 standart, ~30 "qərar dəyişib", ~12 cavabsız; dev ~12, test ~63) + 10 icazə tələ sualı; əvvəlki rolun 15 sualını müstəqil işarələmək (κ) | 2,5 |
| #27 paper | öz bölmələri + bütün paperi bir dəfə oxumaq | 1,5 |
| #28, #29 | öz slaydları, öz bəyanatı | 0,75 |

| Kim | Paper bölmələri | Slaydlarda |
|---|---|---|
| Eldar | Introduction, Data | problem və data |
| Orxan | Experimental Setup, Results | modellər və nəticələr |
| Emil | Method (qraf, həlledici, M3), Related Work | zaman məntiqi və cavab |
| Qəşəm | System və deployment, icazə modeli, Abstract, Conclusion | canlı demo |

## 7. Qaydalar

- `main` qorunur: dəyişiklik yalnız PR ilə, başqa birinin təsdiqi və yaşıl CI ilə. Bir iş = bir branch
  = bir PR. İşə başlayan GitHub-da issue-nu özünə assign edir.
- Yoxlama dövrü: Eldarı Orxan, Orxanı Emil, Emili Qəşəm, Qəşəmi Eldar yoxlayır. Sualların çarpaz
  işarələməsi də eyni dövrlə.
- Test sualları donandan sonra dəyişmir. Test dəstində yalnız bir dəfə ölçülür (#19, 16 dek); bütün
  hədlər dev-də seçilir.
- Hər gün 15 dəqiqə: dünən nə bitdi, bu gün nə edirəm, nə mane olur.
- GPU: ortaq slice; əsas istifadəçilər Orxan və Emil; run-lar checkpoint ilə. Model fallback-ları
  ARCHITECTURE §9-dadır, 15 dekabrdan gec tətbiq olunmur.
- 13 dekabrda yük yoxlanır: bir gündən çox geri qalanın işini ən az yüklü götürür.
