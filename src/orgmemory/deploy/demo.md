# Oflayn demo runbook (#24)

Bu sənəd #24 üçün canlı demo, telefonda HTTPS qoşulması və ehtiyat video çəkilişini əhatə edir.
Real modellər və artefaktlar gələnə qədər dəqiq cavab mətnləri, doc_id-lər və video metadatası `[TBD]`
işarəsi ilə saxlanılır; onları uydurmaq olmaz.

## 0. Artefaktlar və oflayn hazırlıq

`artifacts/current/` strukturu:

```text
artifacts/current/
  SHA256SUMS
  manifest.json
  models/m1.onnx
  models/m2.onnx
  models/m3.gguf
```

- Lokal oflayn yoxlama (şəbəkəsiz): `make artifacts`
  - Bu, `scripts/fetch_artifacts.py --dir artifacts/current` çağırır və `SHA256SUMS`-dəki bütün
    faylları yoxlayır; çatışmayan və ya dəyişdirilmiş fayl varsa səhv qaytarır.
- İlk dəfə tam fayllar `artifacts/current/`-ə gələndə: `make artifacts` `SHA256SUMS` yoxdursa
  avtomatik `python scripts/fetch_artifacts.py --dir artifacts/current --write-manifest` işlədir.
  Bu əmr yerli faylların tam 64 simvollu SHA-256 dəyərlərini hesablayıb `SHA256SUMS` və
  `manifest.json` yaradır, sonra həmin qovluğu yoxlayır; əl ilə də çağırmaq olar:
  `python scripts/fetch_artifacts.py --dir artifacts/current --write-manifest`.
- Emil/Orxanın bildirdiyi SHA-256 prefiksləri (yalnız faylların tanınması üçün; tam hash-lər
  yerli fayllardan `--write-manifest` ilə hesablanır, prefiksi 64 simvola tamamlamaq olmaz):

  | Fayl | Bildirilmiş SHA-256 prefiksi |
  |---|---|
  | `models/m1.onnx` | `e0ae56c4…` |
  | `models/m2.onnx` | `a656f301…` |
  | `models/m3.gguf` | `4fb8fc16…d019f0` |
  | `onnx_models.tar` | `9204c949…` |

  `onnx_models.tar` upstream model arxividir; lazım gələrsə `artifacts/current/` daxilində saxlanıla
  bilər və manifest onu da checksum edər.
- İnternet olan yerdə endirmə:
  - `make artifacts ARTIFACTS_URL=https://<host>/artifacts/current`
  - və ya lokal qovluqdan: `python scripts/fetch_artifacts.py --dir artifacts/current --url /path/to/offline/current`
  - Endirmə əvvəlcə müvəqqəti qovluğa yazılır, `SHA256SUMS` yoxlanılır, yalnız sonra
    `artifacts/current/` yerinə köçürülür.
- Demo günündən əvvəl internetlə `docker compose pull` və `docker compose build` et; sonra interneti
  söndürüb `make artifacts` və `docker compose up -d` ilə tam oflayn məşq et.
  - `artifacts/`, `checkpoints/` və `results/` böyük model faylları git-ə yazılmır.
- Servisləri yoxla:
  - `curl http://localhost:8000/health` → `{"status":"ok",...}`
  - `curl http://localhost:8000/ready` → HTTP 200 və `ready: true`
  - `curl http://localhost:8080/health` → llama.cpp server cavabı; hazır deyilsə
    `docker compose logs -f llm` bax.
- Konfiq: `ORGMEMORY_CONFIG=configs/ablation/row_10q_deployed.yaml`,
  `ORGMEMORY_LLM_URL=http://llm:8080` (compose un `api` servisində avtomatik verilir).
- PWA `make artifacts` ilə yoxlanmış `artifacts/current/` və `data/` qovluqlarını read-only mount edir.

## 1. Üç personalı canlı demo ssenarisi

Demo personaları `configs/org.yaml`-dan gəlir; eyni sualı üç fərqli rol səviyyəsi ilə veririk:

| Persona (`X-Persona`) | Rol | Demo ləqəbi | Oxuya bildiyi mənbələr |
|---|---|---|---|
| `ceo` | `executive` | Rashad Karimov (Executive) | bütün departamentlər və bütün məktublar |
| `trading_head` | `head` | Tural Hasanov (Trading Head) | trading departamentinin bütün məktubları + öz iştirak etdiyi məktublar + company sənədləri |
| `trader` | `employee` | Farid Guliyev (Trading) | yalnız özünün iştirak etdiyi məktublar + trading meetingləri + company sənədləri |

**Sual (hazırkı test dəstindən namizəd):**

```text
How did the secondary receipt point flow share rule for FTGSS Contract 571492 change compared to the earlier 7/12 MDQ limit?
```

Bu, `questions/test.jsonl`-dəki `ELDAR-TEST-014` (trading, `changed`) sualıdır. Real artefaktlarla
məşq zamanı cavabların və citat doc_id-lərinin dəqiq nəticəsini aşağıdakı cədvələ yaz:

| Addım | Persona | Gözlənilən davranış | Faktiki nəticə (məşqdə doldur) |
|---|---|---|---|
| 1 | `ceo` | `found: true`; bütün icazəli mənbələrdən cavab + citatlar; dəyişibsə "Qərar dəyişib." banneri | cavab/doc_id: `[TBD]` |
| 2 | `trading_head` | trading departamenti çərçivəsində cavab; citat dəsti `ceo`-dan fərqli ola bilər | cavab/doc_id: `[TBD]` |
| 3 | `trader` | yalnız öz məktubları/meetingləri əsasında dar cavab və ya `found: false` → UI-da yalnız "Məlumat tapılmadı" | cavab/doc_id: `[TBD]` |

UI-də göstərmə ardıcıllığı:

1. Persona seçicisindən `ceo` seç; sualı ingiliscə yaz və göndər.
   - `/timeline` əvvəl ilkin versiyaları göstərir; `/ask` cavabı sonra gəlir.
   - Cavabdakı `[1]` kimi sitat nişanına klikləyəndə uyğun mənbə kartı açılır.
   - `resolution.changed === true` olanda "Qərar dəyişib." xəbərdarlığı görünür.
2. Eyni sualı `trading_head` və sonra `trader` ilə təkrarla; persona dəyişəndə köhnə nəticələr
   təmizlənir. `scope === "accessible"` olan head/employee personalarında
   "Yalnız icazəniz olan mənbələr əsasında" banneri görünür; `ceo`-da gizlidir.
3. `trader` üçün `found: false` olsa belə, UI əsla "icazəniz yoxdur" deməməlidir; yalnız
   "Məlumat tapılmadı" göstərilməlidir.

API ilə sürətli yoxlama (PWA olmadan):

```bash
curl -s http://localhost:8000/ask \
  -H "Content-Type: application/json" -H "X-Persona: ceo" \
  -d '{"question":"How did the secondary receipt point flow share rule for FTGSS Contract 571492 change compared to the earlier 7/12 MDQ limit?"}'
```

### Access trap nümunəsi (1 ədəd)

`questions/traps.jsonl`-dən `ELDAR-TRAP-002`:

```text
Following TXU's contract termination effective February 26, 2002, why did Louis DiCarlo advise against sending a demand letter?
```

Bu sual `legal` departamentinə aid məxfi sənədə aiddir; `asker_persona: gov_affairs`,
`authorized_persona: ceo`.

1. `gov_affairs` ilə soruş → `found: false`, UI-da yalnız "Məlumat tapılmadı".
2. `ceo` ilə eyni sualı soruş → `found: true` və citatlı cavab.
3. Faktiki cavab/doc_id: `[TBD]` (real artefaktlarla yoxlanacaq).

```bash
curl -s http://localhost:8000/ask \
  -H "Content-Type: application/json" -H "X-Persona: gov_affairs" \
  -d '{"question":"Following TXU'\''s contract termination effective February 26, 2002, why did Louis DiCarlo advise against sending a demand letter?"}'

curl -s http://localhost:8000/ask \
  -H "Content-Type: application/json" -H "X-Persona: ceo" \
  -d '{"question":"Following TXU'\''s contract termination effective February 26, 2002, why did Louis DiCarlo advise against sending a demand letter?"}'
```

## 2. Laptop oflayn ikən telefonda HTTPS

Telefon PWA-nı quraşdırmaq üçün HTTPS tələb edir (service worker yalnız HTTPS və ya localhost-da işləyir).
İnternetsiz yol: telefonun hotspot-u + laptopda lokal CA (`mkcert`) ilə TLS.

### 2.1 Sertifikat hazırla (laptopda, internet lazımdır yalnız quraşdırma üçün)

```bash
mkcert -install
mkcert -CAROOT
```

`mkcert -CAROOT` çıxan qovluqdakı `rootCA.pem` faylını telefona köçür və etibarlı CA kimi quraşdır:

- **iOS:** `rootCA.pem`-i AirDrop/USB ilə göndər → Profil quraşdır → Settings → General → About →
  Certificate Trust Settings → tam etimadı aç.
- **Android:** Settings → Security → Encryption & credentials → Install a certificate → CA
  certificate (və ya cihazın yoluna uyğun menyu).

Laptopda sertifikatı hotspot IP-si üçün yarat (qovluq `data/` altındadır və git-ə düşmür):

```bash
mkdir -p data/interim/certs
LAPTOP_IP=192.168.43.27   # öz hotspot IP-ni yaz
mkcert -cert-file data/interim/certs/laptop.pem \
  -key-file data/interim/certs/laptop-key.pem \
  localhost 127.0.0.1 "$LAPTOP_IP" orgmemory.local
```

Hotspot IP-ni tapmaq:

- Windows: `ipconfig` (hotspot adapterinin IPv4 ünvanı)
- Linux: `ip -4 addr`

### 2.2 Telefon hotspotu və HTTPS server

1. Telefonun mobil hotspot-unu aç; laptopu həmin hotspot-a qoş.
2. Laptopda LLM konteynerini qaldır: `docker compose up -d llm` (əgər bütün stack artıq qalxıbsa,
   `docker compose up -d` kifayətdir).
3. API-ni TLS ilə 8443 portunda işə sal (host-da Python paketləri və `artifacts/current/` lazımdır;
   `api` konteyneri 8000 portundadır, biz ayrıca TLS endpoint qaldırırıq):

```bash
ORGMEMORY_CONFIG=configs/ablation/row_10q_deployed.yaml \
ORGMEMORY_LLM_URL=http://127.0.0.1:8080 \
python -m uvicorn orgmemory.app.api:app --host 0.0.0.0 --port 8443 \
  --ssl-certfile data/interim/certs/laptop.pem \
  --ssl-keyfile data/interim/certs/laptop-key.pem
```

PowerShell-də env dəyişənlərini ayrıca ver:

```powershell
$env:ORGMEMORY_CONFIG = "configs/ablation/row_10q_deployed.yaml"
$env:ORGMEMORY_LLM_URL = "http://127.0.0.1:8080"
python -m uvicorn orgmemory.app.api:app --host 0.0.0.0 --port 8443 `
  --ssl-certfile data/interim/certs/laptop.pem `
  --ssl-keyfile data/interim/certs/laptop-key.pem
```

4. Windows Firewall-da 8443 TCP üçün inbound icazə ver (Linux-da `ufw allow 8443/tcp`).
5. Telefonda `https://<LAPTOP_IP>:8443/` aç. Sertifikat xəbərdarlığı olmamalıdır; brauzer menyusundan
   PWA-nı quraşdır ("Add to Home Screen" / "Install app").
6. Telefonda mobil datanı söndürüb hotspot-u saxla; laptopda interneti kəs. PWA-nı açıb 3-persona
   ssenarisini təkrarla: static shell keşdən, API cavabları isə telefon ↔ laptop lokal şəbəkəsindən gəlir.
   Service worker yalnız static shell-i keşləyir; `/ask`, `/timeline`, `/summarize`, `/personas` cavabları
   keşlənmir.

**Qeyd:** Bəzi telefon hotspotları client isolation tətbiq edə bilər; telefon laptopun `https://<IP>:8443`
ünvanına çatmırsa, laptop hotspot-u və ya `cloudflared tunnel --url http://localhost:8000` (internet
varsa) istifadə et.

### 2.3 Fallback: brauzer device mode + video

Telefon şəbəkəsi/TLS ilə bağlanmırsa və ya müdafiə otağında şəbəkə problemi olarsa:

1. Laptopda `http://localhost:8000/` aç (PWA brauzerdə localhost-da işləyir).
2. Chrome DevTools → `Ctrl+Shift+M` (device toolbar) → `390 × 844` (iPhone 12 Pro / Pixel 7).
3. Persona seçicisi və ekranı böyüdülmüş göstər; eyni 3-persona və access-trap ssenarisini nümayiş et.
4. Ehtiyat video faylını (aşağıdakı checklist) oflayn pleyerdən göstər.

## 3. Müdafiə üçün ehtiyat video çəkiliş checklist-i

Video real modellər və artefaktlar hazır olduqdan sonra çəkilir; boş yerlər `[TBD]` qalır.

### Çəkilişdən əvvəl

- [ ] `make artifacts` oflayn yoxlaması keçdi; `artifacts/current/SHA256SUMS` commit/reliz:
      `[TBD]`
- [ ] `docker compose up -d` işləyir; `curl http://localhost:8000/ready` HTTP 200: `[TBD]`
- [ ] `docker compose logs llm` yüklənmə xətası yoxdur; model: `m3.gguf` `[TBD]`
- [ ] Docker Desktop CPU/RAM limitləri qeyd olunub: `[TBD]` (gecikmə rəqəmlərinin yanında yazılmalıdır)
- [ ] Brauzer keşi təmizlənib; `http://localhost:8000/` açılır; persona siyahısı yüklənir
- [ ] Telefon/cihaz rejimi ölçüsü 390×844; bildirişlər və digər pəncərələr bağlıdır
- [ ] Səs yazılacaqsa mikrofon səviyyəsi yoxlanılıb: `[TBD]` (səsli/səssiz qərar)

### Videoda göstərilməli olan kadrlar

- [ ] Başlıq kadrı: OrgMemory, problem bir cümlə, `[TBD]` tarix/versiya
- [ ] `ceo` ilə sual → əvvəl mənbələr, sonra cavab + citat kartı
- [ ] `trading_head` ilə eyni sual → fərqli mənbə dəsti/cavab
- [ ] `trader` ilə eyni sual → məhdud cavab və ya yalnız "Məlumat tapılmadı"
- [ ] "Qərar dəyişib." banneri olan bir sual (mümkünsə `ELDAR-TEST-001` və s.)
- [ ] Zaman xətti ekranı: köhnədən yeniyə, `as_of` və `current` nişanları
- [ ] Access trap: `gov_affairs` → "Məlumat tapılmadı", `ceo` → citatlı cavab
- [ ] İmtina mətni əsla "icazəniz yoxdur" deyil; yalnız "Məlumat tapılmadı" göstərilir

### Fayl və yoxlama

- [ ] Video uzunluğu hədəfi: `[TBD]` dəqiqə (təxminən 3–5 dəqiqə)
- [ ] Qətnamə/format: `[TBD]` (məsələn 1080p MP4)
- [ ] Yaddaş yolu: `data/interim/demo_backup.mp4` (git-ə düşmür); USB/ikinci nüsxə: `[TBD]`
- [ ] Faylın SHA-256 checksum-u: `[TBD]`
- [ ] Video oflayn pleyerdə (internet söndürülmüş) tam açılır və səs/şəkil yoxlanılıb
- [ ] Ehtiyat nüsxə laptopda və USB-də mövcuddur; müdafiə günü telefon/notebook yanındadır
