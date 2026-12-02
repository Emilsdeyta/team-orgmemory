# Komandaya xoş gəldin: buradan başla

Bu sənəd repo-nu ilk dəfə açan üzv üçündür. Oxuduqdan sonra bilməlisən:
nə qurulub, nə qalıb, sən nə edəcəksən və nəyi heç vaxt etməməlisən. Oxumaq 15 dəqiqə çəkir.

Layihənin bütöv mənzərəsi (məqsəd, əhatə, zaman planı, risklər) bir səhifədədir:
[PLAN.md](PLAN.md). Rolunun tam təsviri isə [roles/](roles/) qovluğundadır.

## 1. Layihə bir abzasda

OrgMemory şirkətin e-poçtlarına, iclaslarına və sənədlərinə suallara mənbə göstərərək cavab verir və
**köhnəlmiş qərarı cari qərardan ayırır**. Martda büdcə $2M təsdiqlənib, iyunda $1.5M-a endirilibsə,
adi RAG mart məktubunu tapıb köhnə rəqəmi deyir; OrgMemory iyun versiyasını cari kimi göstərir və
dəyişikliyi qeyd edir. Hər kəs yalnız görməyə icazəsi olanı görür: rəhbər hər şeyi, işçi yalnız
iştirak etdiyi məktubları və ona açıq olanları.

Elmi sual: tarix məlumatı və zaman qrafı "köhnəlmiş qərar" səhvini adi RAG-a və sadə "tarixə görə
sırala" heuristikasına nisbətən nə qədər azaldır? Üç model öyrədirik: M1 (retriever), M2 (zaman
reranker), M3 (cavab modeli, LoRA). Data realdır: Enron e-poçtları, QMSum, MeetingBank.

## 2. İndiyə qədər nə edilib

| Nə | Harada | Vəziyyət |
|---|---|---|
| Arxitektura v1.1: dizayn, data formatları, qiymətləndirmə protokolu, qərarlar jurnalı | [ARCHITECTURE.md](ARCHITECTURE.md) | hazır |
| Hər rolun faylları, tapşırıqları, alətləri | [WORKPLAN.md](WORKPLAN.md) | hazır |
| Enron oxuyucusu, sabit `doc_id`, korpus statistikası | `src/orgmemory/ingest/` | işləyir |
| Korpus yoxlaması: 30 qutu, 136,702 məktub, ~5,600 sual→cavab cütü, ~1,180 "qərar dəyişib" namizədi | [DATA.md](../DATA.md), `results/enron_stats/` | hazır |
| Data formatları (`Message`, `Candidate`, `EvalItem` …) | `src/orgmemory/schemas.py` | hazır |
| Pipeline interfeysləri və hər mərhələnin başlanğıc versiyası | `src/orgmemory/pipeline.py`, `*/components.py` | işləyir |
| İcazə qatı: rollar, "default olaraq qadağan", hər mərhələdən sonra yoxlama | `src/orgmemory/access.py` | işləyir |
| API: `/ask` persona ilə, `/personas`, `/health` | `src/orgmemory/app/api.py` | işləyir |
| Testlər (44): icazə, pipeline, contract testləri, API | `tests/` | CI-da yaşıl |
| 34 issue, 5 mərhələ, etiketlər, qorunan `main` | GitHub | hazır |

**Hələ olmayanlar (sizin işiniz):** təmizlənmiş real korpus, bölgü, sual dəstləri, BM25/dense
axtarış, qraf, M1/M2/M3 modelləri, PWA, Docker ilə tam deployment, paper. Hamısı issue kimi yazılıb.

Bu gün sistem kiçik bir test korpusunda uçdan-uca işləyir: sual gəlir, icazə yoxlanır, axtarılır,
cavab mənbə ilə qayıdır. Hər rol öz mərhələsini real versiya ilə əvəz edəcək.

## 3. Repo xəritəsi

```
src/orgmemory/
  schemas.py        bütün modulların danışdığı data formatları (dəyişmək üçün hamının razılığı lazımdır)
  pipeline.py       mərhələ interfeysləri və icazə yoxlaması olan pipeline
  access.py         kim nəyi görə bilər
  store.py          korpus: JSONL məktublar və parçalar
  registry.py       mərhələ → ad → implementasiya
  ingest/  labels/  graph/  query/  retrieval/  summarize/  eval/  app/
                    hər modulun öz components.py faylı var: implementasiyanı orada qeydə alırsan
configs/            default.yaml (əsas), dev.yaml (test korpusu), org.yaml (şöbələr)
docs/               ARCHITECTURE.md, WORKPLAN.md, bu fayl, mockup.html
tests/              testlər və tests/fixtures/ (yalnız kod testi üçün kiçik korpus)
scripts/            data yükləmə, korpus yoxlaması
results/  runs/     kiçik nəticə faylları və eksport olunmuş run-lar (git-ə gedir)
data/               böyük data (git-ə GETMİR)
```

## 4. İlk 30 dəqiqə

1. **Dəvəti qəbul et.** E-poçtuna GitHub-dan repo dəvəti gəlməlidir.
2. **Repo-nu klonla və adını qur.** Commit-lərin sənin adına düşməsi üçün e-poçt GitHub hesabındakı ilə
   eyni olmalıdır:
   ```bash
   git clone https://github.com/Emilsdeyta/team-orgmemory
   cd team-orgmemory
   git config user.name "Ad Soyad"
   git config user.email <GitHub hesabının e-poçtu>
   ```
3. **Quraşdır və yoxla** (Python 3.11):
   ```bash
   make setup     # make yoxdursa: python -m pip install -r requirements-dev.txt && python -m pip install -e . --no-deps
   make test      # make yoxdursa: python -m pytest -q          → 44 passed
   make dev       # make yoxdursa: python -m uvicorn orgmemory.app.api:app --reload --port 8000
   ```
4. **Sistemi özün sına.** Brauzerdə `http://localhost:8000/docs` aç, `POST /ask`-da `X-Persona`
   sahəsinə əvvəl `ceo`, sonra `trader` yaz və eyni sualı ver:
   `{"question": "What is the litigation reserve?"}`. Rəhbər cavab alır, treyder "tapılmadı" alır.
   İcazə qatının necə işlədiyini belə görürsən.
5. **Rolunu seç.** [WORKPLAN.md](WORKPLAN.md)-də dörd rol var (A Data və qiymətləndirmə, B Axtarış,
   C Yaddaş və cavab, D Məhsul). Komanda ilə razılaşıb seç, rolunun issue-larını GitHub-da özünə təyin et.

## 5. Gündəlik iş axını

```
issue seç → budaq aç → kiçik commit-lər → PR aç → başqa rol yoxlayır → CI yaşıl → merge
```

```bash
git switch main && git pull
git switch -c <adın>/<mövzu>              # məs. aysel/enron-threads
# ... işlə, test yaz ...
make lint && make test
git commit -m "feat(ingest): quote-matched reply links"
git push -u origin <adın>/<mövzu>
gh pr create                              # və ya GitHub-da "Compare & pull request"
```

- PR-ın mətnində `Closes #N` yaz: PR birləşəndə issue avtomatik bağlanır.
- `main` qorunur: birbaşa push mümkün deyil. Birləşmək üçün başqa rolun bir təsdiqi və yaşıl CI lazımdır.
- Yoxlama dövrü: A-nın PR-ına B, B-ninkinə C, C-ninkinə D, D-ninkinə A baxır.
- Kiçik və tez-tez: günə ən azı bir push. Son gün yığılan kod contribution kimi sayılmır.
- Commit mesajı: `type(area): xülasə`. Növlər və sahələr [CONTRIBUTING.md](../CONTRIBUTING.md)-dədir.

## 6. Öz mərhələni necə qoşursan

Nümunə: B rolu BM25 retriever-i əlavə edir.

```python
# src/orgmemory/retrieval/bm25.py
class Bm25Retriever:
    def __init__(self, store): ...
    def retrieve(self, plan, readable, k):
        # yalnız `readable` içindəki məktubları qiymətləndir, ən yaxşı k-nı qaytar
        ...

# src/orgmemory/retrieval/components.py  (yalnız öz modulunun faylı)
@register("retriever", "bm25s")
def make_bm25s(store, cfg):
    return Bm25Retriever(store)
```

```yaml
# config-də seç
pipeline:
  retriever: bm25s
```

`make test` sənin yeni retriever-ini avtomatik yoxlayır: nəticələr sıralanıbmı, icazəsiz məktub
qaytarırmı. Pipeline da hər mərhələdən sonra yoxlayır: icazəsiz məktub keçsə, sorğu xəta ilə dayanır.

## 7. Data

- **Yükləmə:** `make data` CMU arxivini `data/raw/enron/`-a endirir (~423 MB, açılmış ~1.7 GB).
  `data/` qovluğu git-ə getmir.
- **Format:** təmizlənmiş korpus `data/interim/messages.jsonl`-dır (`store.py`-dakı format). Onu A
  rolu yazır, qalanları oxuyur. Hazır olana qədər hamı `tests/fixtures/toy_org.jsonl` ilə işləyir.
- **Açar:** məktub həmişə `doc_id` ilə tanınır (məzmun hash-i). Fayl yolu açar deyil: Windows fayl
  adının sonundakı nöqtəni silir.
- **Saat:** "keçən il", "indi" korpus saatına görədir (`corpus.now`), kompüterin saatına görə yox.

## 8. Heç vaxt etmə

| Etmə | Niyə |
|---|---|
| Data, checkpoint, `kaggle.json`, `.env`, token commit etmək | repo publicdir; `.gitignore` adi halları tutur |
| Test dəstinə baxıb nəyisə tənzimləmək, onu bir dəfədən çox işlətmək | brief-ə görə avtomatik bal kəsilir; hər hədd **dev**-də seçilir |
| Sual yazanda sistemin cavablarına baxmaq | test dəsti qərəzli olur |
| LLM ilə data, sual və ya etiket yaratmaq | layihə "yalnız real data" iddiası üzərində qurulub |
| Başqa modulun `components.py`-nı redaktə etmək | paralel PR-lar toqquşur |
| `schemas.py`-ı və ya JSONL formatını tək dəyişmək | bütün modullar ona bağlıdır; hamının təsdiqi lazımdır |
| Axtarışdan **sonra** icazə süzgəci qoymaq və ya LLM-ə icazəsiz mətn vermək | LLM gördüyünü başqa sözlərlə deyə bilər; süzgəc həmişə əvvəldir |
| Qrafda icazəni yoxlamadan qonşu əlavə etmək | "əvəz etdi" kənarı başqa şöbənin məxfi məktubuna apara bilər |
| Məxfi (hamıya açıq olmayan) data ilə model öyrətmək | model çəkiləri məxfi məzmunu yadda saxlaya bilər |
| `rank_bm25`, `In-Reply-To`, kompüter saatı, fayl yolu ilə açar | arxitekturada səbəbi ilə rədd edilib (§12 qərarlar jurnalı) |
| GPU-da cədvəldən kənar və ya başqa bölmənin slice-ında iş işlətmək | brief-ə görə bal kəsilir |

## 9. Tez-tez rast gəlinən problemlər

| Problem | Həll |
|---|---|
| `ModuleNotFoundError: orgmemory` | `make setup` (və ya `pip install -e . --no-deps`) |
| `ModuleNotFoundError: fastapi` | `requirements-dev.txt` quraşdırılmayıb: `make setup` |
| `corpus.now is not set` | config-də `corpus.now` tarixini yaz (dev.yaml-da var) |
| Contract testi düşür: "retrievers must filter before ranking" | retriever `readable`-dan kənar məktub qaytarır; süzgəci qiymətləndirmədən əvvəl qoy |
| `AccessViolation` | hansısa mərhələ icazəsiz məktub ötürüb; bu bug-dır, xəta mesajı mərhələni göstərir |
| CI-da `E501 Line too long` | sətir limiti 110-dur: `ruff format <fayl>` |
| Windows-da yollar fərqlidir | yol yox, `doc_id` işlət |

## 10. Bundan sonra nə olacaq

| Mərhələ | Son tarix | Nə hazır olmalıdır |
|---|---|---|
| Data təməli | 2 dek | təmiz korpus, zəncirlər, namizədlər, dondurulmuş bölgü; baseline-lar uçdan-uca |
| Qiymətləndirmə dəstləri | 5 dek | 50 dev + 250 test sualı (κ ilə), təlim etiketləri, metrikalar |
| Modellər və ablation | 10 dek | M1, M2, M3 üç seed ilə; qraf; həlledici; ablation cədvəli |
| Məhsul və deployment | 14 dek | telefonda PWA, Docker, kvantlaşdırma, CPU benchmark, demo video |
| Buraxılış | 18 dek, 23:59 | paper, slaydlar, contribution report, `v1.0-final` teqi |
| Müdafiə | 20 dek | 15 dəqiqə təqdimat, hər üzvə fərdi suallar |

**Kritik yol:** C #2 (zəncirlər) → B #9 (namizədlər) → A #3 (bölgü) → D #8 (sual formatı) →
hamı 300 sual yazır. Sual yazmaq yalnız bölgü donandan sonra başlayır. Bu zəncirdə geri qalan
olsa, digərləri öz işini saxlayıb kömək edir.

## 11. Kimə nə sual

- Layihə işi və tapşırıqlar: GitHub issue-da şərh yaz, sahibini `@` ilə qeyd et.
- GPU girişi və cədvəli: MLOps komandası, onların elan etdiyi kanalla.
- Kurs qaydaları: müəllim (layihə sualları üçün brief-dəki e-poçt).

## 12. Müdafiəni yadda saxla

Müdafiədə hər üzvə **fərdi** suallar verilir və istənilən moduldan soruşula bilər. Ona görə
başqasının PR-ına baxanda onu həqiqətən başa düş. AI alətlərindən istifadə etmək olar, amma hər
sətri izah edə bilməlisən və istifadə paperin "Tools & Acknowledgements" bölməsində açıqlanır.
WORKPLAN.md-də hər rol üçün "müdafiədə soruşula bilər" sualları var: özününkülərdən başla.
