# Slides · Role D: System, Deployment & Demo (#28)

4 slides (≤ 4 bullets each) for the 15-minute figure-driven defence talk (`presentation/presentation.pdf`).
Unmeasured results from `#20` faithfulness/H3 remain pending (rater sheets not yet submitted); `#33` access results and `#23` CPU measurements are synced, and `row 10q` was not part of the locked run.

---

## Slide 1 · Pre-retrieval Access Control & Indistinguishable Refusal

- **Three role levels (`OrgPolicy`, `configs/org.yaml`):** `executive` reads all mail; `head` reads their departments plus employee rules; `employee` reads only participated, department-visible and company-visible mail.
- **Readable set first (`AccessIndex`):** retrieval, graph expansion, reranking, resolver, timeline and the LLM prompt receive only readable messages; `access.check` guards every stage.
- **Same refusal for missing or restricted:** an unreadable or unmatched query returns `found=false` with no sentences and no timeline, so the UI never reveals that restricted mail exists.
- **Scope and audit:** `scope=accessible` shows the "Yalnız icazəniz olan mənbələr əsasında" banner; audit logs record user, role, `found`, citations and latency, with question text off by default. Leak rate `0.0%` (0 leaks in 1,790 trap and persona requests; `#33`).

**Visual / Figure:** Three-column persona matrix (`executive` / `head` / `employee`) over the same mail store, with a locked pre-retrieval filter and identical "not found" refusal card.

---

## Slide 2 · CPU API & PWA Mobile Demo

- **FastAPI routes:** `/health`, `/ready`, `/personas`, `/ask`, `/timeline`, `/summarize`; `X-Persona` identifies the caller, and an unknown persona returns HTTP 401.
- **Evidence-first flow:** `/timeline` paints sources and versions before `/ask` returns citations; resolution (`as_of`, `current`, `changed`) completes before answer generation.
- **Installable PWA:** Azerbaijani UI with Ask, Timeline and Summarize tabs, persona switcher, "Məlumat tapılmadı" refusal state, and citation `[n]` links that open source cards.
- **Change banner:** `resolution.changed=true` displays "Qərar dəyişib." with the current version, while the timeline marks `is_as_of` and `is_current` versions.

**Visual / Figure:** Phone mock-up showing the Ask screen after `/timeline` paints, with numbered citations, source card, persona selector and "Qərar dəyişib." banner.

---

## Slide 3 · Offline CPU Deployment (`row 10q`)

- **Deployed config:** `configs/ablation/row_10q_deployed.yaml` runs the full pipeline (`calendar`, `hybrid`, `graph`, `m2_time`, `temporal`, `m3`) with artifact paths.
- **M1 / M2:** ONNX dynamic int8 quantisation with `reduce_range=True`; `OnnxEncoder` and `OnnxPairScorer` run on CPU without PyTorch in the API process.
- **M3:** merged LoRA adapter → f16 GGUF → `Q4_K_M` (`m3.gguf` plus provenance sidecar), served by a separate `llama.cpp` HTTP server at `ORGMEMORY_LLM_URL`.
- **Measurements (\#23):** CPU p95 latency `39.57 s` full answer and `13.75 s` retrieval; API-process peak RSS `1,878.5 MB` (separate `llama.cpp` server excluded); artifact footprint `1,311.0 MB` (`104.7 + 266.0 + 940.4 MB`); throughput `0.044 q/s` and cost `$3.04 / 1k`; TTFT `n/a (not measured)` (`/ask` returns one JSON response, no SSE stream). `row 10q` was not part of the locked run; on dev, 10 candidates gives MRR@10 `91.67` against `89.2` at 30 candidates.

**Visual / Figure:** Deployment diagram (`api` container + separate `llm` container) with `artifacts/current/{m1.onnx,m2.onnx,m3.gguf}` read-only mounts and the API/LLM HTTP boundary.

---

## Slide 4 · Canlı Demo & Oflayn Hazırlıq

- **One question, three personas:** run the same English question as `ceo` → `trading_head` → `trader`; each switch clears old results and narrows evidence to the readable set.
- **Offline artifacts:** `make artifacts` verifies `SHA256SUMS` and `artifacts/current/` (`m1.onnx`, `m2.onnx`, `m3.gguf`, `manifest.json`); `/ready` checks pipeline and personas.
- **Local stack:** `docker compose up` starts `api` and `llm` with `configs/ablation/row_10q_deployed.yaml` and read-only `artifacts/` and `data/` mounts.
- **Phone offline:** local CA (`mkcert`) + phone hotspot with HTTPS on port 8443; fallback is browser device mode plus a recorded video; offline rehearsal checklist is prepared, while recorded rehearsal outputs are not yet committed to the repository.

**Visual / Figure:** Offline topology (`phone → hotspot → laptop HTTPS → api → llm`) next to a demo checklist (artifacts verified, `/ready` green, three-persona rehearsal, backup video).
