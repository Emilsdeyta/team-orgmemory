# One entry point per task. On Windows without make, run the commands after each target by hand.
PY ?= python
ENRON_DIR ?= data/raw/enron/maildir
ENRON_CSV ?=
TOP_N ?= 30
ENRON_TAR ?= data/raw/enron/enron_mail_20150507.tar.gz
NEGATIVES ?= data/interim/bm25_negatives.jsonl
ARTIFACTS_DIR ?= artifacts/current
ARTIFACTS_URL ?=

.PHONY: setup data stats interim clean-data threads changes split messages chunks guard negatives labels l5l6 bench test lint dev api docker artifacts tables pdfs reproduce

setup:            ## install pinned dependencies + this package
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

data:             ## download and extract the CMU Enron corpus into data/raw/enron
	bash scripts/download_enron.sh

stats:            ## count Enron, pick the TOP_N most active mailboxes -> results/enron_stats
	$(PY) -m orgmemory.ingest.enron_stats $(if $(ENRON_CSV),--csv $(ENRON_CSV),--maildir $(ENRON_DIR)) --top $(TOP_N) --out results/enron_stats

interim:          ## clean + deduplicate the selected mailboxes -> data/interim/clean.parquet
	$(PY) -m orgmemory.ingest.build_clean $(if $(wildcard $(ENRON_DIR)),--maildir $(ENRON_DIR),--tar $(ENRON_TAR))

clean-data: interim  ## alias used in docs/WORKPLAN.md

threads:          ## reply links, threads and groups -> data/interim/threads.parquet
	$(PY) -m orgmemory.ingest.threads

changes:          ## change candidates and the per-group flag for the split -> data/interim/change_candidates.parquet
	$(PY) -m orgmemory.ingest.changes

split:            ## frozen train/val/test split by unit -> splits/enron_groups.csv.gz (+ .sha256)
	$(PY) -m orgmemory.ingest.split

messages:         ## build messages.jsonl with threads, splits and access metadata (#1, #32)
	$(PY) -m orgmemory.ingest.build_messages

chunks:           ## chunks of <=256 bge tokens with a date | sender | subject header (#4) -> data/interim/chunks.jsonl
	$(PY) -m orgmemory.ingest.chunk

guard:            ## run leakage guard on frozen dev/test/trap questions -> results/enron_stats/guard_counts.json
	$(PY) -m orgmemory.ingest.run_guard --update-data-md

negatives:        ## BM25 hard negatives for the L1 questions (#5 -> #11) -> data/interim/bm25_negatives.jsonl
	$(PY) -m orgmemory.retrieval.negatives --out $(NEGATIVES)

labels:           ## build train/val L1-L4 labels with guard enforcement -> data/labels/
	$(PY) -m orgmemory.labels.build_labels $(if $(wildcard $(NEGATIVES)),--bm25-negatives $(NEGATIVES))

l5l6:             ## M3 training data (#12): pinned QMSum + MeetingBank, L5 grounded QA and L6 summaries -> data/labels/l5_*, l6_*
	$(PY) -m orgmemory.ingest.download_meetings
	$(PY) -m orgmemory.labels.grounded_qa
	$(PY) -m orgmemory.labels.meetingbank

freeze:           ## merge the question drafts into questions/{dev,test,traps}.jsonl (#10); see labels/freeze.py
	$(PY) -m orgmemory.labels.freeze $(FREEZE_ARGS)

hybrid-negatives: ## zero-shot hybrid negatives for M2 (#15); needs the encoder, run it on the GPU
	$(PY) -m orgmemory.retrieval.negatives --retriever hybrid --guarded data/interim/guarded_doc_ids.txt \
		--out data/interim/hybrid_negatives.jsonl

access-eval:      ## leak rate, refusal accuracy, executive change (#33) -> results/access/
	$(PY) -m orgmemory.eval.access_eval

bench:            ## run CPU-only deployment benchmark -> results/bench/
	$(PY) -m orgmemory.deploy.bench_cpu

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

dev:              ## API on the toy corpus with the starting pipeline -> http://localhost:8000/docs
	ORGMEMORY_CONFIG=configs/dev.yaml $(PY) -m uvicorn orgmemory.app.api:app --reload --port 8000

api:              ## run the API locally on :8000
	$(PY) -m uvicorn orgmemory.app.api:app --host 0.0.0.0 --port 8000

docker:
	docker build -t orgmemory .

artifacts:        ## verify/fetch checksummed artifacts/current; hash local files if SHA256SUMS is absent
	@if [ -z "$(ARTIFACTS_URL)" ] && [ ! -f "$(ARTIFACTS_DIR)/SHA256SUMS" ]; then \
		$(PY) scripts/fetch_artifacts.py --dir $(ARTIFACTS_DIR) --write-manifest; \
	fi
	$(PY) scripts/fetch_artifacts.py --dir $(ARTIFACTS_DIR) $(if $(ARTIFACTS_URL),--url $(ARTIFACTS_URL))

tables:           ## generate report/generated/*.tex from results/ (or [TBD] scaffolding)
	$(PY) scripts/results_to_latex.py

pdfs:             ## build presentation/presentation.pdf and contribution_report.pdf (#30)
	$(PY) scripts/build_pdfs.py

reproduce:        ## headline numbers from a clean checkout (frozen test set, once per config/seed)
	$(PY) -m orgmemory.eval.ablation --mode test --once
