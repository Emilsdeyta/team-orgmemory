# Role C · Memory and answers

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

You own the part that makes OrgMemory different from plain RAG: knowing that the June message
replaces the March one, choosing the version valid at the question's time, and writing an answer that
says so, with sources, or says "not found". You are the reference person for the temporal story at
the defence. H2b (the graph helps) and H3 (LoRA reduces hallucination) are yours.

### 3. What you own

| # | Task | Files | Days | Milestone | Depends on |
|---|---|---|---:|---|---|
| #2 | Reply links, threads and groups | `ingest/threads.py` (start: `scripts/audit_enron.py`) | 2.0 | Data foundation | #1 (A) |
| #4 | Chunks of at most 256 tokens | `ingest/chunk.py` | 0.5 | Data foundation | #1 (A) |
| #12 | L5 and L6 from QMSum and MeetingBank | `labels/qmsum.py`, `labels/meetingbank.py` | 1.0 | Evaluation sets | — |
| #17 | Temporal graph and supersedes edges | `graph/build.py`, `graph/expand.py`, `graph/components.py` | 1.5 | Models and ablation | #2 |
| #34 | Access-aware expansion, resolver, timeline | `graph/expand.py`, `graph/resolver.py` | 0.5 | Models and ablation | #17 |
| #16 | Temporal resolver, thresholds from dev | `graph/resolver.py`, `graph/components.py` | 1.0 | Models and ablation | #13 (B) |
| #18 | M3: LoRA, abstain gate, citation alignment | `summarize/train_lora.py`, `summarize/m3.py`, `summarize/cite.py`, `summarize/components.py` | 2.5 | Models and ablation | #12 |

Own work 9.0 days + shared work 4.75 days (75 questions + 10 trap questions, paper sections Method
and Related Work, 3–4 slides, contribution statement). Your PRs are reviewed by **D**; you review **B**.

### 4. Interfaces

| You consume | From |
|---|---|
| `messages.jsonl` with the removed quote kept per message | A (#1) |
| Ranked candidates with scores | B (#5, #15) |
| Frozen dev thresholds and metrics | B (#13), A |
| llama.cpp server and its HTTP client `src/orgmemory/llm.py` | D (#7) |

| You produce | For |
|---|---|
| `thread_id`, `group_id` for every message | A (split, labels), B (mining) |
| Chunks (`Chunk` records) | B (indexes), M3 |
| Expander `graph`, resolver `temporal`, answerers `zero_shot`, `m3` registered in your `components.py` | the pipeline, A's ablation |
| Timeline data (resolver chain) | D (Timeline screen) |
| M3 LoRA adapter, merged model for GGUF | D (#22) |

### 5. Build plan

1. **#2 Threads.** Parent links in order of precision: (a) quote match, the normalised first ~300
   characters of a reply's quoted block equal the start of an earlier body; (b) fallback, same
   normalised subject, reply sender among the parent's recipients, parent the latest such message
   within 14 days. Threads = connected components; groups = threads sharing a non-generic subject
   (generic list + the 50 most frequent subjects). Hand-check 200 links.
2. **#4 Chunks.** Windows of at most 256 tokens, stride 32, each starting with
   `YYYY-MM-DD | sender | subject`; `chunk_id = doc_id:i`.
3. **#12 L5/L6.** L5: a QMSum query plus four numbered chunks (gold spans and distractors), target =
   gold answer with the ids of the chunks holding gold spans; 15% of items pair the query with chunks
   of another meeting and the target is `NOT_FOUND`. L6: MeetingBank segment → human summary. Keep the
   official splits. This does not depend on Enron: start on day 1.
4. **#17 Graph.** NetworkX DiGraph: Message, Thread, Group, Person (from headers). Edges: reply_to,
   in_thread, in_group, supersedes (b → a when same group, b later, cosine ≥ τ_sup with the **frozen**
   bge-base encoder, b not an acknowledgement, ≥15 tokens). Expansion from the top 10: thread
   neighbours and the supersedes chain, at most +30. Hand-check 100 supersedes edges.
5. **#34 Access.** Expansion adds only readable neighbours; resolver and timeline work only on
   readable candidates; a test shows a supersedes edge into another department's private mail is not
   followed.
6. **#16 Resolver.** The rule of ARCHITECTURE §4: relevant = score ≥ τ_rel; chain = same group or
   supersedes-connected to the top candidate; as_of = latest ≤ window end; current = latest;
   changed = current supersedes as_of. τ values from dev.
7. **#18 M3.** Qwen2.5-1.5B-Instruct, LoRA r = 16, α = 32, all linear projections, bf16, 2,048 tokens,
   loss on answer tokens only, 3 seeds. Abstain gate before the LLM (best score < τ_abstain → not
   found). Sentence citation alignment: each sentence → most similar given chunk, unsupported ones
   flagged. References: zero-shot 1.5B and 7B. Answerer `zero_shot` (via D's `llm.py`) and `m3`.

### 6. Mandatory decisions

1. **Threads come from quoted text first, subject second.** There is no In-Reply-To in Enron.
2. **Groups are the scope of versions and the split unit;** the definition is shared with A and B.
3. **supersedes edges use the frozen bge-base encoder,** not M1, so ablating M1 does not change the graph.
4. **The resolver is a rule, not a model.** Thresholds come from dev; no learning, no test tuning.
5. **Expansion is capped (+30) and readable-only.** Never follow an edge into an unreadable message.
6. **M3 is trained only on QMSum and MeetingBank** (public, readable by everyone), never on Enron
   mail: weights can memorise and repeat confidential text.
7. **Grounded format with citations and 15% NOT_FOUND.** Plain summaries teach neither citing nor refusing.
8. **The LLM sees at most four readable chunks and 1,024 prompt tokens;** at most 150 new tokens.
9. **Qwen2.5-1.5B only** (no 3B: budget and non-commercial licence); 7B zero-shot as reference.
10. **Faithfulness is judged against the given context,** never against what the model "knows":
    Enron is part of The Pile.

### 7. Mandatory checks

- [ ] Unit tests for both linking rules on hand-made threads, including a forward and a Lotus quote.
- [ ] Link precision on 200 random links and the group-size distribution are in DATA.md.
- [ ] Every chunk maps back to exactly one message; token-length histogram recorded.
- [ ] Supersedes precision on 100 hand-checked edges; τ_sup chosen on dev and written to the config.
- [ ] `tests/test_contracts.py` passes for `graph` and `temporal`; a leak test for supersedes edges exists.
- [ ] Resolver unit tests on version chains: as-of before the first version → nothing decided;
      changed true only when current supersedes as_of.
- [ ] M3 overfits 50 L5 items before the full run; a second member reviews 10 L5 items.
- [ ] M3 refusal on unanswerable dev items and false refusal on answerable ones are both reported.
- [ ] GGUF Q4 quality checked against bf16 with D before the product uses it.

### 8. Numbers you report

Link precision, group sizes, supersedes precision; H2b (graph vs no graph, TA@1); H3 (LoRA vs
zero-shot hallucination rate, gap to 7B); refusal and false-refusal rates; faithfulness proxy vs
human. Paper: Method (graph, resolver, M3) and Related Work.

### 9. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Quote matching links too few messages | Lean on the subject rule, report the split of links by rule |
| Supersedes precision low | Raise τ_sup, restrict to same thread; report precision honestly |
| M3 training does not fit the GPU slot | Shorter sequences (1,536), gradient checkpointing, fewer epochs |
| M3 refuses too often | Lower the NOT_FOUND share or τ_abstain on dev; report the trade-off |

### 10. Done when

Threads, groups and chunks are delivered; the graph, resolver and M3 are registered, tested and
measured on dev with 3 seeds; no expansion ever crosses the access boundary.

### 11. Defence: you must be able to answer

- Enron has no In-Reply-To. How did you rebuild threads, and how good is it? *Quote match, then
  subject + participants + 14 days; precision on 200 links.*
- Why is the resolver a rule? *"Latest version before the window end" is arithmetic; learning it
  adds noise and needs labels we do not have. Relevance is learned (M2), selection is computed.*
- How did M3 learn to say "not found" from real data? *15% of QMSum queries paired with chunks of
  another meeting; the target is NOT_FOUND. No text was generated.*
- Why is M3 not trained on Enron? *Confidential mail in the weights could leak to people who may not
  read it.*

### 12. Tools

NetworkX, transformers, peft, datasets, torch (bf16), sentence-transformers (frozen encoder),
llama.cpp (GGUF conversion with D), pytest.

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

OrgMemory-ni adi RAG-dan fərqləndirən hissə sənindir: iyun məktubunun mart məktubunu əvəz etdiyini
bilmək, sualın vaxtı üçün qüvvədə olan versiyanı seçmək və bunu mənbələrlə deyən, ya da "tapılmadı"
deyən cavab yazmaq. Müdafiədə zaman məsələsinin əsas izahçısı sənsən. H2b (qraf kömək edir) və
H3 (LoRA uydurmanı azaldır) sənindir.

### 3. Sahib olduğun işlər

| # | Tapşırıq | Fayllar | Gün | Mərhələ | Asılıdır |
|---|---|---|---:|---|---|
| #2 | Cavab bağlantıları, zəncirlər, qruplar | `ingest/threads.py` (başlanğıc: `scripts/audit_enron.py`) | 2,0 | Data təməli | #1 (A) |
| #4 | Ən çox 256 tokenlik parçalar | `ingest/chunk.py` | 0,5 | Data təməli | #1 (A) |
| #12 | QMSum və MeetingBank-dan L5, L6 | `labels/qmsum.py`, `labels/meetingbank.py` | 1,0 | Qiym. dəstləri | — |
| #17 | Zaman qrafı və "əvəz etdi" kənarları | `graph/build.py`, `graph/expand.py`, `graph/components.py` | 1,5 | Modellər | #2 |
| #34 | İcazəli genişlənmə, həlledici, timeline | `graph/expand.py`, `graph/resolver.py` | 0,5 | Modellər | #17 |
| #16 | Zaman həlledicisi, hədlər dev-dən | `graph/resolver.py`, `graph/components.py` | 1,0 | Modellər | #13 (B) |
| #18 | M3: LoRA, abstain, sitat uyğunlaşdırması | `summarize/train_lora.py`, `summarize/m3.py`, `summarize/cite.py`, `summarize/components.py` | 2,5 | Modellər | #12 |

Öz işin 9,0 gün + ortaq iş 4,75 gün (75 sual + 10 tələ sualı, paperdə Method və Related Work,
3–4 slayd, contribution bəyanatı). Sənin PR-larını **D** yoxlayır, sən **B**-nin PR-larını yoxlayırsan.

### 4. İnterfeyslər

| Alırsan | Kimdən |
|---|---|
| Hər məktub üçün silinmiş sitat saxlanmış `messages.jsonl` | A (#1) |
| Ballarla sıralanmış namizədlər | B (#5, #15) |
| Dev-də dondurulmuş hədlər və metrikalar | B (#13), A |
| llama.cpp server və onun HTTP klienti `src/orgmemory/llm.py` | D (#7) |

| Verirsən | Kimə |
|---|---|
| Hər məktub üçün `thread_id`, `group_id` | A (bölgü, etiketlər), B (namizədlər) |
| Parçalar (`Chunk`) | B (indekslər), M3 |
| Öz `components.py`-ında qeydə alınmış `graph` expander, `temporal` resolver, `zero_shot`, `m3` answerer-lər | pipeline, A-nın ablation-u |
| Timeline datası (həlledicinin zənciri) | D (Zaman xətti ekranı) |
| M3 LoRA adapteri, GGUF üçün birləşmiş model | D (#22) |

### 5. İş planı

1. **#2 Zəncirlər.** Dəqiqlik sırası ilə ana məktub bağlantıları: (a) sitat uyğunluğu, cavabın sitat
   blokunun normallaşdırılmış ilk ~300 simvolu əvvəlki məktubun başlanğıcı ilə eynidir; (b) ehtiyat,
   eyni normallaşdırılmış mövzu, cavabı göndərən ana məktubun alıcılarındandır, ana məktub 14 gün
   ərzində belə olan ən son məktubdur. Zəncirlər = bağlı komponentlər; qruplar = ümumi olmayan eyni
   mövzulu zəncirlər (ümumi siyahı + ən çox rast gəlinən 50 mövzu). 200 bağlantını əl ilə yoxla.
2. **#4 Parçalar.** Ən çox 256 token, addım 32, hər biri `YYYY-MM-DD | göndərən | mövzu` ilə başlayır;
   `chunk_id = doc_id:i`.
3. **#12 L5/L6.** L5: QMSum sualı + dörd nömrələnmiş parça (qızıl hissələr və yayındırıcılar), hədəf =
   qızıl cavab və qızıl hissələri saxlayan parçaların id-ləri; nümunələrin 15%-ində sual başqa iclasın
   parçaları ilə verilir və hədəf `NOT_FOUND` olur. L6: MeetingBank seqmenti → insan xülasəsi. Rəsmi
   bölgülər saxlanır. Enron-dan asılı deyil: ilk gündən başla.
4. **#17 Qraf.** NetworkX DiGraph: Message, Thread, Group, Person (başlıqlardan). Kənarlar: reply_to,
   in_thread, in_group, supersedes (eyni qrup, b daha gec, **dondurulmuş** bge-base ilə kosinus ≥ τ_sup,
   b təşəkkür məktubu deyil, ≥15 token olanda b → a). İlk 10-dan genişlənmə: zəncir qonşuları və
   supersedes zənciri, ən çox +30. 100 supersedes kənarını əl ilə yoxla.
5. **#34 İcazə.** Genişlənmə yalnız icazəli qonşuları əlavə edir; həlledici və timeline yalnız icazəli
   namizədlərlə işləyir; test göstərir ki, başqa şöbənin məxfi məktubuna aparan supersedes kənarı izlənmir.
6. **#16 Həlledici.** ARCHITECTURE §4-dəki qayda: uyğun = bal ≥ τ_rel; zəncir = ən yaxşı namizədlə eyni
   qrup və ya supersedes ilə bağlı; as_of = pəncərənin sonuna qədər ən son; current = ən son;
   changed = current as_of-u əvəz edir. τ dəyərləri dev-dən.
7. **#18 M3.** Qwen2.5-1.5B-Instruct, LoRA r = 16, α = 32, bütün xətti proyeksiyalar, bf16, 2 048 token,
   itki yalnız cavab tokenlərində, 3 seed. LLM-dən əvvəl abstain qapısı (ən yaxşı bal < τ_abstain →
   tapılmadı). Cümlə-sitat uyğunlaşdırması: hər cümlə → ən oxşar verilmiş parça, dəstəksizlər işarələnir.
   Müqayisə: zero-shot 1.5B və 7B. Answerer-lər: `zero_shot` (D-nin `llm.py`-ı ilə) və `m3`.

### 6. Mütləq qərarlar

1. **Zəncirlər əvvəl sitatdan, sonra mövzudan qurulur.** Enron-da In-Reply-To yoxdur.
2. **Qruplar versiyaların sərhədi və bölgü vahididir;** tərif A və B ilə ortaqdır.
3. **supersedes kənarları M1 ilə yox, dondurulmuş bge-base ilə qurulur,** ona görə M1-in ablation-u
   qrafı dəyişmir.
4. **Həlledici model deyil, qaydadır.** Hədlər dev-dən; öyrətmə yox, test üzərində tənzimləmə yox.
5. **Genişlənmə məhduddur (+30) və yalnız icazəlidir.** İcazəsiz məktuba aparan kənar heç vaxt izlənmir.
6. **M3 yalnız QMSum və MeetingBank ilə öyrədilir** (açıq, hamıya icazəli), heç vaxt Enron məktubları
   ilə: model çəkiləri məxfi mətni yadda saxlayıb təkrarlaya bilər.
7. **Sitatlı format və 15% NOT_FOUND.** Adi xülasələr nə mənbə göstərməyi, nə də imtina etməyi öyrədir.
8. **LLM ən çox dörd icazəli parça və 1 024 prompt tokeni görür;** ən çox 150 yeni token yazır.
9. **Yalnız Qwen2.5-1.5B** (3B yox: büdcə və qeyri-kommersiya lisenziyası); 7B zero-shot müqayisə üçün.
10. **Sadiqlik verilmiş kontekstə görə qiymətləndirilir,** modelin "bildiyinə" görə yox: Enron The
    Pile-ın tərkibindədir.

### 7. Mütləq yoxlamalar

- [ ] Əl ilə qurulmuş zəncirlərdə hər iki bağlantı qaydası üçün unit test (forward və Lotus sitatı daxil).
- [ ] 200 təsadüfi bağlantıda dəqiqlik və qrup ölçülərinin paylanması DATA.md-dədir.
- [ ] Hər parça dəqiq bir məktuba qayıdır; token uzunluğu histoqramı yazılıb.
- [ ] 100 əl ilə yoxlanmış kənarda supersedes dəqiqliyi; τ_sup dev-də seçilib və config-ə yazılıb.
- [ ] `graph` və `temporal` üçün `tests/test_contracts.py` keçir; supersedes kənarları üçün sızma testi var.
- [ ] Versiya zəncirlərində həlledici testləri: birinci versiyadan əvvəlki as-of → heç nə qərarlaşmayıb;
      changed yalnız current as_of-u əvəz edəndə true.
- [ ] Tam qaçışdan əvvəl M3 50 L5 nümunəsini overfit edir; başqa üzv 10 L5 nümunəsini yoxlayır.
- [ ] M3-ün cavabsız dev suallarında imtinası və cavablı suallarda yanlış imtinası yazılıb.
- [ ] Məhsul istifadə etməzdən əvvəl GGUF Q4 keyfiyyəti D ilə bf16-ya qarşı yoxlanıb.

### 8. Göstərdiyin rəqəmlər

Bağlantı dəqiqliyi, qrup ölçüləri, supersedes dəqiqliyi; H2b (qraflı və qrafsız, TA@1); H3 (LoRA və
zero-shot uydurma nisbəti, 7B ilə fərq); imtina və yanlış imtina; sadiqlik proksisi və insan
qiymətləndirməsi. Paper: Method (qraf, həlledici, M3) və Related Work.

### 9. Risklər və ehtiyat yolları

| Risk | Ehtiyat yolu |
|---|---|
| Sitat uyğunluğu az məktubu bağlayır | Mövzu qaydasına söykən, bağlantıların qaydalar üzrə bölgüsünü yaz |
| supersedes dəqiqliyi aşağıdır | τ_sup-u artır, eyni zəncirlə məhdudlaşdır; dəqiqliyi dürüst yaz |
| M3 öyrədilməsi GPU vaxtına sığmır | Qısa ardıcıllıq (1 536), gradient checkpointing, az epoxa |
| M3 tez-tez imtina edir | Dev-də NOT_FOUND payını və ya τ_abstain-i azalt; fərqi yaz |

### 10. Hazır sayılır, əgər

Zəncirlər, qruplar və parçalar təhvil verilib; qraf, həlledici və M3 qeydə alınıb, test olunub və
dev-də 3 seed ilə ölçülüb; heç bir genişlənmə icazə sərhədini keçmir.

### 11. Müdafiə: bu suallara cavab verə bilməlisən

- Enron-da In-Reply-To yoxdur. Zəncirləri necə bərpa etdin və nə qədər dəqiqdir? *Sitat uyğunluğu,
  sonra mövzu + iştirakçılar + 14 gün; 200 bağlantıda dəqiqlik.*
- Həlledici niyə qaydadır? *"Pəncərənin sonuna qədər ən son versiya" hesabdır; onu öyrətmək səs-küy
  əlavə edir və bizdə olmayan etiketlər tələb edir. Uyğunluq öyrənilir (M2), seçim hesablanır.*
- M3 real data ilə "tapılmadı" deməyi necə öyrəndi? *QMSum suallarının 15%-i başqa iclasın parçaları
  ilə verildi, hədəf NOT_FOUND idi. Heç bir mətn generasiya olunmayıb.*
- M3 niyə Enron ilə öyrədilmir? *Çəkilərdəki məxfi məktub onu oxumağa icazəsi olmayana sıza bilər.*

### 12. Alətlər

NetworkX, transformers, peft, datasets, torch (bf16), sentence-transformers (dondurulmuş encoder),
llama.cpp (D ilə GGUF çevirmə), pytest.
