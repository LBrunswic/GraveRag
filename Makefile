# =============================================================================
# TabCL — one-`make` end-to-end product.
#
#   make            # setup -> warmup -> data -> index -> serve  (then open the URL)
#                   # opens a local search webpage at http://127.0.0.1:8000
#
# Idempotent: each step is guarded by a stamp file under .make/, so re-running
# `make` only redoes work whose inputs changed.
#
# NETWORK MAP (everything else runs fully offline once the cache is warmed):
#   setup    NETWORK if the conda env is missing (creates it / installs deps).
#            With a warmed wheelhouse this too is offline (--no-index, see `lock`).
#   warmup   NETWORK — the one-time model pull (HF weights -> .hfcache + ollama).
#   mlflow   NETWORK — opens an SSH tunnel to the node1 tracking server.
#   serve-node1          OFFLINE — opens an SSH tunnel to the node1 serve server.
#   serve-node1-provision NETWORK — one-time: rsync code+data -> node1, warm caches.
#   data     OFFLINE — synthetic corpus is local; the EDGAR fetch is a BEST-EFFORT
#            network sub-step that degrades gracefully (so `data` never needs net).
#   index / serve / eval / reproduce / train   OFFLINE (run under $(OFFLINE)).
# Chain (default goal): setup -> warmup -> data -> index -> serve.
#
# Granular targets: setup warmup data datasets index serve chat reproduce train eval lock clean
# Override knobs:   make serve PORT=8001 / make train TRAIN_ARGS="--max_steps 8000"
# =============================================================================

SHELL         := /bin/bash
PROJECT       := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ENV           ?= tabcl
CONDA_BASE    ?= /home/maxbrain/miniconda3
RUN           := $(CONDA_BASE)/bin/conda run --no-capture-output -n $(ENV)
STAMP         := $(PROJECT)/.make

DATA          ?= $(PROJECT)/data
DB            ?= $(PROJECT)/rag/index/tabcl_lancedb
HOST          ?= 127.0.0.1
PORT          ?= 8000
OLLAMA_MODEL  ?= llama3.2:3b

# `make chat DATA=/my/folder` indexes THAT folder into its own isolated index
# (never the demo corpus, never generating synthetic data) and opens a grounded
# chat REPL over it. With no DATA override it reuses the default demo index $(DB).
CHAT_DB       ?= $(if $(filter $(DATA),$(PROJECT)/data),$(DB),$(PROJECT)/rag/index/chat_$(notdir $(patsubst %/,%,$(DATA))))

# Offline bundle home (env + model caches for an air-gapped node1 rebuild). Kept
# OUTSIDE the repo (multi-GB, not git-friendly). Holds wheelhouse/ + hfcache/ +
# ollama/ — see `make lock` and the env-parity notes.
BUNDLE        ?= $(PROJECT)/../TabCL-offline

# Project-local HF cache so the demo is self-contained (host default is huge).
# Set BEFORE any HF import; warmup populates it once, then everything is offline.
export HF_HOME := $(PROJECT)/.hfcache
export HF_HUB_DISABLE_TELEMETRY := 1
# Prefix for the steps that must run with the network down (cache already warmed).
OFFLINE       := HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Optional pass-through args
BENCH_ARGS    ?=
TRAIN_ARGS    ?=
INDEX_ARGS    ?=          # extra flags for `rag.build_index` (e.g. INDEX_ARGS="--device cpu")
CHAT_ARGS     ?=          # extra flags for `rag.chat_cli` (e.g. CHAT_ARGS="--tabicl -k 12")

.DEFAULT_GOAL := serve
.PHONY: all serve chat setup warmup data datasets index reproduce train eval lock clean distclean help \
        mlflow mlflow-stop mlflow-status \
        serve-node1 serve-node1-stop serve-node1-status serve-node1-provision

# --- MLflow experiment tracking (Sprint 7) --------------------------------- #
# Single tracking system: server runs on node1 (heavy compute host) bound to
# localhost; the laptop reaches it over an SSH tunnel — no LAN exposure, offline.
NODE1         ?= node1
MLFLOW_PORT   ?= 5000
MLFLOW_URI    := http://127.0.0.1:$(MLFLOW_PORT)
export MLFLOW_DISABLE_TELEMETRY := true
export DO_NOT_TRACK := true

# --- node1 serving (low-heat path) ----------------------------------------- #
# The full serve stack (bge-m3 + reranker + TabICL + Ollama chat LLM) overheats
# the laptop GPU. Run it on node1 (RTX 4090 24 GB) bound to localhost; the laptop
# reaches it over an SSH tunnel — same pattern as `make mlflow`. Driver:
# mlops/serve_ctl.sh {up|down|status|provision}.
SERVE_PORT    ?= 8000
SERVE_URI     := http://127.0.0.1:$(SERVE_PORT)
CHAT_MODEL    ?= llama3:latest
# node1 uvicorn bind address. Default 127.0.0.1 keeps the locked localhost-only
# posture (reach via the SSH tunnel). `make serve-node1 SERVE_HOST=0.0.0.0`
# exposes it on node1's LAN IP directly (no auth — LAN-trusted use only).
SERVE_HOST    ?= 127.0.0.1

all: serve

# --------------------------------------------------------------------------- #
# 1. setup — verify the conda env + core deps (creates env if missing).
#    [NETWORK] only when the env is missing (conda env create pulls wheels).
#    For an offline rebuild use the wheelhouse: `pip install --no-index
#    --find-links <bundle>/wheelhouse -r requirements.lock.txt` (see `make lock`).
# --------------------------------------------------------------------------- #
setup: $(STAMP)/setup
$(STAMP)/setup: environment.yml | $(STAMP)
	@conda env list 2>/dev/null | grep -qE '(^|/)$(ENV)[[:space:]]' \
	  || { echo "[setup] creating conda env '$(ENV)'"; conda env create -f environment.yml; }
	@$(RUN) python -c "import torch, fastapi, uvicorn, lancedb, sentence_transformers, tabicl, ollama; \
print('[setup] deps OK — torch', torch.__version__, '| cuda', torch.cuda.is_available())"
	@touch $@

# --------------------------------------------------------------------------- #
# 2. warmup — [NETWORK] the one-time model pull: HF models -> $HF_HOME + the
#    ollama llama3.2:3b blob. After this everything below runs with the net down.
# --------------------------------------------------------------------------- #
warmup: $(STAMP)/warmup
$(STAMP)/warmup: $(STAMP)/setup | $(STAMP)
	$(RUN) python serve/warmup.py
	@command -v ollama >/dev/null 2>&1 \
	  && ollama pull $(OLLAMA_MODEL) \
	  || echo "[warmup] ollama not on PATH — install it + run 'ollama pull $(OLLAMA_MODEL)' for LLM query parsing"
	@touch $@

# --------------------------------------------------------------------------- #
# 3. data — [OFFLINE] generate the synthetic corpus locally. The real EDGAR
#           sample is a BEST-EFFORT network sub-step that fails soft (offline ->
#           synthetic-only), so this target never *requires* the network.
#           Skips whatever is already present.
# --------------------------------------------------------------------------- #
data: $(STAMP)/data
$(STAMP)/data: $(STAMP)/setup | $(STAMP)
	@if ls $(DATA)/synthetic/*.xlsx >/dev/null 2>&1; then \
	  echo "[data] synthetic corpus already present — skipping"; \
	else \
	  echo "[data] generating synthetic trading-floor corpus"; \
	  $(RUN) python scripts/gen_synthetic_corpus.py --seed 42 --out $(DATA)/synthetic --n-workbooks 24; \
	fi
	@if ls $(DATA)/real_sample/*.csv >/dev/null 2>&1; then \
	  echo "[data] real EDGAR sample already present — skipping"; \
	else \
	  echo "[data] fetching small real EDGAR sample (network)"; \
	  $(RUN) python scripts/fetch_real_sample.py --quarter 2024q4 --out $(DATA)/real_sample \
	    || echo "[data] real-sample fetch failed (offline?) — continuing with synthetic only"; \
	fi
	@touch $@

# --------------------------------------------------------------------------- #
# datasets — [NETWORK] one-step download of EVERY dataset a fresh machine needs,
#   so you can go offline afterwards: the RAG corpus (synthetic + EDGAR, via the
#   `data` target) AND the OpenML benchmark datasets used by `make reproduce`.
# --------------------------------------------------------------------------- #
datasets: data
	@echo "[datasets] pre-fetching the OpenML benchmark datasets (cached for offline runs)"
	$(RUN) python tabicl_repro/run_benchmark.py --download-only
	@echo "[datasets] all corpus + benchmark data present."

# --------------------------------------------------------------------------- #
# 4. index — [OFFLINE] build the LanceDB hybrid index (skips if already built).
# --------------------------------------------------------------------------- #
index: $(STAMP)/index
$(STAMP)/index: $(STAMP)/data $(STAMP)/warmup | $(STAMP)
	@if [ -f "$(DB)/build_stats.json" ]; then \
	  echo "[index] index already built at $(DB) — skipping (use 'make distclean' to force rebuild)"; \
	else \
	  echo "[index] building hybrid index over $(DATA)"; \
	  $(OFFLINE) $(RUN) python -m rag.build_index --data $(DATA) --db $(DB); \
	fi
	@touch $@

# --------------------------------------------------------------------------- #
# 5. serve — [OFFLINE] launch the FastAPI app + web UI on localhost.
#    Ollama is probed soft (regex-fallback parsing if the daemon is down).
# --------------------------------------------------------------------------- #
serve: $(STAMP)/index
	@echo "[serve] NOTE: this serves on the LAPTOP GPU. For the team's live demo use 'make serve-node1' (runs on $(NODE1) + SSH tunnel -> $(SERVE_URI))."
	@curl -sf http://localhost:11434/api/version >/dev/null 2>&1 \
	  || echo "[serve] WARNING: Ollama daemon not reachable on :11434 — query parsing falls back to regex. Start with 'ollama serve &'."
	@echo "[serve] open  http://$(HOST):$(PORT)  in your browser (Ctrl-C to stop)"
	$(OFFLINE) $(RUN) python -m uvicorn serve.model_server:app --host $(HOST) --port $(PORT)

# --------------------------------------------------------------------------- #
# 6. chat — [OFFLINE] grounded chatbot over a folder of YOUR spreadsheets.
#    Indexes the folder ONCE into its own index ($(CHAT_DB)) — never touching the
#    demo corpus and never generating synthetic data — then opens a terminal REPL
#    with citable answers (rag/chat_cli.py over the same engine as POST /chat).
#      make chat DATA=/path/to/your/spreadsheets   # chat over your data
#      make chat                                    # chat over the bundled demo corpus
#      make chat REBUILD=1 DATA=/path/...           # force a re-index
#      make chat CHAT_ARGS="--tabicl -k 12"         # pass flags to the REPL
#    Needs Ollama running + the chat model pulled ('ollama pull $(CHAT_MODEL)').
# --------------------------------------------------------------------------- #
chat: $(STAMP)/warmup $(if $(filter $(DATA),$(PROJECT)/data),$(STAMP)/data)
	@[ -n "$(REBUILD)" ] && { echo "[chat] REBUILD=1 -> removing $(CHAT_DB)"; rm -rf "$(CHAT_DB)"; } || true
	@if [ -f "$(CHAT_DB)/build_stats.json" ]; then \
	  echo "[chat] using existing index $(CHAT_DB)  (REBUILD=1 to rebuild)"; \
	else \
	  echo "[chat] indexing $(DATA) -> $(CHAT_DB)"; \
	  $(OFFLINE) $(RUN) python -m rag.build_index --data "$(DATA)" --db "$(CHAT_DB)" $(INDEX_ARGS); \
	fi
	@curl -sf http://localhost:11434/api/version >/dev/null 2>&1 \
	  || echo "[chat] WARNING: Ollama not reachable on :11434 — answers will say 'insufficient context'. Run 'ollama serve &' and 'ollama pull $(CHAT_MODEL)'."
	$(OFFLINE) $(RUN) python -m rag.chat_cli --db "$(CHAT_DB)" --model "$(CHAT_MODEL)" $(CHAT_ARGS)

# --------------------------------------------------------------------------- #
# Auxiliary targets
# --------------------------------------------------------------------------- #
# Reproduce the TabICLv2 benchmark direction on a small OpenML subset (GPU).
reproduce: $(STAMP)/setup
	$(RUN) python tabicl_repro/run_benchmark.py $(BENCH_ARGS)

# Train the small from-scratch TabICLv2 method-demo model.
train: $(STAMP)/setup
	$(RUN) python tabicl_train/train_small.py $(TRAIN_ARGS)

# Bring up MLflow: start the node1 server (idempotent) + open the SSH tunnel.
# UI -> http://127.0.0.1:$(MLFLOW_PORT) ; the laptop uses MLFLOW_TRACKING_URI=$(MLFLOW_URI).
mlflow:
	NODE1=$(NODE1) MLFLOW_PORT=$(MLFLOW_PORT) bash mlops/mlflow_ctl.sh up
	@echo "[mlflow] UI: $(MLFLOW_URI)   export MLFLOW_TRACKING_URI=$(MLFLOW_URI)"

# Tear down the tunnel + the node1 server.
mlflow-stop:
	NODE1=$(NODE1) MLFLOW_PORT=$(MLFLOW_PORT) bash mlops/mlflow_ctl.sh down

mlflow-status:
	NODE1=$(NODE1) MLFLOW_PORT=$(MLFLOW_PORT) bash mlops/mlflow_ctl.sh status

# --- node1 serving (recommended low-heat path) ----------------------------- #
# One-time: rsync code+data -> node1, then warm its caches (env deps, HF weights,
# the two ollama chat models, the LanceDB index). [NETWORK on node1].
serve-node1-provision:
	NODE1=$(NODE1) SERVE_PORT=$(SERVE_PORT) TABCL_CHAT_MODEL=$(CHAT_MODEL) \
	  bash mlops/serve_ctl.sh provision

# Bring up serving on node1 (idempotent) + open the SSH tunnel; browse the UI at
# $(SERVE_URI). node1's server reaches its own Ollama on localhost — no 2nd tunnel.
serve-node1:
	NODE1=$(NODE1) SERVE_PORT=$(SERVE_PORT) TABCL_CHAT_MODEL=$(CHAT_MODEL) SERVE_HOST=$(SERVE_HOST) \
	  bash mlops/serve_ctl.sh up
	@echo "[serve-node1] browse: $(SERVE_URI)   (Ctrl-C not needed — runs on $(NODE1); 'make serve-node1-stop' to tear down)"
	@if [ "$(SERVE_HOST)" = "0.0.0.0" ]; then \
	  echo "[serve-node1] LAN-exposed (SERVE_HOST=0.0.0.0): also reachable at http://$$(ssh $(NODE1) hostname -I 2>/dev/null | awk '{print $$1}'):$(SERVE_PORT)"; \
	fi

# Tear down the tunnel + the node1 server (port-scoped, safe).
serve-node1-stop:
	NODE1=$(NODE1) SERVE_PORT=$(SERVE_PORT) bash mlops/serve_ctl.sh down

serve-node1-status:
	NODE1=$(NODE1) SERVE_PORT=$(SERVE_PORT) bash mlops/serve_ctl.sh status

# RAG sanity / mini-ablation: same query with and without the TabICL channel.
eval: $(STAMP)/index
	@echo "=== baseline (2-channel hybrid + rerank) ==="
	$(OFFLINE) $(RUN) python -m rag.search_cli -k 5 \
	  "USD interest-rate swaps maturing in 2027 with notional over 50M"
	@echo "=== + TabICL within-table channel ==="
	$(OFFLINE) $(RUN) python -m rag.search_cli -k 5 --tabicl \
	  "USD interest-rate swaps maturing in 2027 with notional over 50M"

# Refresh the exact pip lockfile from the live env (env-parity / reproducibility).
# [OFFLINE] freezing the env needs no network; building the wheelhouse below does.
# One-time online, to vendor the offline bundle for an air-gapped node1 rebuild:
#   make lock                                              # -> requirements.lock.txt
#   $(RUN) pip download -r requirements.lock.txt -d $(BUNDLE)/wheelhouse
#   rsync -a $(PROJECT)/.hfcache/ $(BUNDLE)/hfcache/        # 6.6G HF weights
#   rsync -a <ollama llama3.2:3b manifest+blobs> $(BUNDLE)/ollama/   # ~2G
# Rebuild node1 offline (ONE command after rsync of $(BUNDLE)):
#   conda create -n $(ENV) python=3.11 -y && \
#   conda run -n $(ENV) pip install --no-index --find-links $(BUNDLE)/wheelhouse \
#     -r requirements.lock.txt
lock: $(STAMP)/setup
	$(RUN) pip freeze --all > requirements.lock.txt
	@echo "[lock] wrote requirements.lock.txt ($$(wc -l < requirements.lock.txt) pkgs)."
	@echo "[lock] offline bundle home: BUNDLE=$(BUNDLE) (wheelhouse/ hfcache/ ollama/)"

$(STAMP):
	@mkdir -p $@

# Safe clean: drop stamps + bytecode (keeps the index, data, and warm caches).
clean:
	rm -rf $(STAMP)
	find $(PROJECT) -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true

# Destructive: also remove the built index + project-local HF cache.
distclean: clean
	rm -rf $(DB) $(PROJECT)/.hfcache

help:
	@echo "TabCL targets:"
	@echo "  make            full chain -> serves http://$(HOST):$(PORT)  (default)"
	@echo "  make setup      verify/create the '$(ENV)' conda env + deps"
	@echo "  make warmup     [NETWORK] download HF models -> .hfcache + 'ollama pull $(OLLAMA_MODEL)' (one-time)"
	@echo "  make data       generate synthetic corpus + fetch real EDGAR sample (if data/ empty)"
	@echo "  make datasets   [NETWORK] download EVERYTHING (corpus + OpenML benchmark sets) for offline use"
	@echo "  make index      build the LanceDB hybrid index (if missing)"
	@echo "  make serve      launch FastAPI + web UI (offline)"
	@echo "  make chat       grounded chatbot REPL; 'make chat DATA=/my/folder' chats over YOUR spreadsheets"
	@echo "  make lock       refresh requirements.lock.txt from the env (env-parity)"
	@echo "  make reproduce  TabICLv2 benchmark subset    | make train   small from-scratch model"
	@echo "  make eval       RAG mini-ablation (TabICL on/off)"
	@echo "  make mlflow     start node1 MLflow server + SSH tunnel -> $(MLFLOW_URI)"
	@echo "  make mlflow-stop / mlflow-status   tear down / report the tracking server"
	@echo "  make serve-node1-provision  [NETWORK] one-time: rsync code+data -> $(NODE1) + warm caches"
	@echo "  make serve-node1            low-heat serving on $(NODE1) + SSH tunnel -> $(SERVE_URI)"
	@echo "  make serve-node1-stop / serve-node1-status   tear down / report the node1 server"
	@echo "  make clean      drop .make stamps + __pycache__   | make distclean  also drop index + .hfcache"
