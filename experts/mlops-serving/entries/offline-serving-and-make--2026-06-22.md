---
topic: "Packaging a fully-offline local RAG app: FastAPI static page + JSON API, HF/sentence-transformers offline caching, Ollama structured-JSON query parsing, single Makefile"
expert: mlops-serving-expert
date: 2026-06-22
sources:
  - "https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables"
  - "https://huggingface.co/docs/transformers/installation"
  - "https://www.sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html"
  - "https://docs.ollama.com/capabilities/structured-outputs"
  - "https://ollama.com/blog/structured-outputs"
  - "https://github.com/ollama/ollama (install.sh, model library)"
  - "https://fastapi.tiangolo.com/reference/staticfiles/"
  - "Local host probe: ollama 0.5.7 (server) / 0.6.2 (py client), hf_hub 1.20.1, transformers 5.12.1, sentence-transformers 5.6.0, fastapi 0.138.0, uvicorn 0.49.0, RTX 4090 Laptop 16GB"
confidence: high
---

# Offline serving (HF + Ollama) and the one-`make` packaging

## Key takeaways

- **Ollama IS installed on this host.** `ollama 0.5.7` server at `/usr/local/bin/ollama`, python client
  `ollama==0.6.2` in the `tabcl` env, daemon reachable at `http://localhost:11434`. **Structured JSON
  output works here today** — I live-tested `format=PydanticModel.model_json_schema()` +
  `options={"temperature":0}` against the running 0.5.7 server and got clean, schema-valid JSON.
  Pulled models: `llama3:latest`(8B,4.7GB), `deepseek-r1:{1.5b,8b,14b,32b}`. **No small *instruct* model
  is pulled yet** — the deepseek-r1 ones are reasoning models that emit `<think>…</think>` and are a poor
  fit for terse JSON parsing. **Setup dependency: `ollama pull llama3.2:3b`** (recommended; ~2GB on disk,
  ~3–4GB VRAM) for fast query→JSON parsing. Alt: `qwen2.5:3b-instruct` (~1.9GB). Server 0.5.7 is older
  than the client; optional `curl -fsSL https://ollama.com/install.sh | sh` re-run upgrades it (not
  required — structured outputs landed in server 0.5.0).
- **HF / sentence-transformers offline = 3 env vars + a one-time warm-up.** Set them BEFORE importing
  (HF reads env at import time): `HF_HOME=$(PROJECT)/.hfcache`, then `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` for offline runs. Warm-up = run once online with offline UNset to populate the
  cache; thereafter the same code reads only local files. `TRANSFORMERS_OFFLINE`/`HF_HUB_OFFLINE` being
  set makes huggingface_hub treat the Hub as offline (cache-only; raises if a needed file is missing).
- **Project-local cache:** point `HF_HOME` at a repo dir; the model blobs live under `$HF_HOME/hub`.
  Note this host's default `~/.cache/huggingface` is already **87 GB** — pinning a project-local `HF_HOME`
  keeps the demo self-contained and avoids surprise re-downloads.
- **FastAPI serving:** one app = `FileResponse("web/index.html")` at `/`, JSON `/search` + `/predict`
  routes, and `app.mount("/static", StaticFiles(directory="web"), name="static")` for assets. Run
  `uvicorn serve.model_server:app --host 127.0.0.1 --port 8000` to bind localhost-only. Load the embedder
  + TabICL once at startup (module/`lifespan`), not per request.
- **Makefile:** default target chains `setup → data → embed → index → serve`; make each step idempotent
  with stamp files (`.make/` sentinels) so re-runs are cheap and offline. Activate the env per-recipe with
  `conda run -n tabcl …` (simplest, robust) or `.ONESHELL:` + `source …/conda.sh && conda activate tabcl`.

## Details

### 1. HuggingFace / sentence-transformers offline operation (verified vs hf_hub 1.20.1 docs)

Env vars (huggingface_hub env-var reference):
- `HF_HOME` — root for everything HF stores (token + cache). Default `~/.cache/huggingface` (unless
  `XDG_CACHE_HOME`). **Set this project-local to pin the cache.**
- `HF_HUB_CACHE` — where repo snapshots live. Default `$HF_HOME/hub`. Setting `HF_HOME` is enough.
- `HF_HUB_OFFLINE` — boolean (`1|ON|YES|TRUE`, case-insensitive). When set, **no HTTP to the Hub**;
  only cached files are used, error if a needed file isn't cached. Also skips the "is there a newer
  version?" HEAD request, so loads are faster.
- `TRANSFORMERS_OFFLINE` — `transformers`' equivalent; per HF docs, `HF_HUB_OFFLINE` is treated as true if
  **either** `HF_HUB_OFFLINE` **or** `TRANSFORMERS_OFFLINE` is set. Set both for belt-and-suspenders across
  `transformers` + `huggingface_hub`. (Optionally `HF_DATASETS_OFFLINE=1` if `datasets` is used.)
- `HF_HUB_DISABLE_TELEMETRY=1` — good hygiene for a closed/offline box.
- Note: `HF_HUB_ENABLE_HF_TRANSFER` is now **deprecated** (Hub is Xet-backed); use `HF_XET_HIGH_PERFORMANCE=1`
  if you want max download throughput during warm-up.

How warm-up → offline reuse works:
1. **Warm-up (online, once):** with offline vars UNSET, instantiate the model so files download into
   `$HF_HOME/hub`:
   ```python
   import os; os.environ["HF_HOME"] = "/home/maxbrain/TabCL/.hfcache"   # set BEFORE HF imports
   from sentence_transformers import SentenceTransformer
   SentenceTransformer("BAAI/bge-small-en-v1.5")   # downloads into $HF_HOME/hub
   ```
   (Or pre-stage exactly with `huggingface_hub.snapshot_download(repo_id=..., local_dir=...)`.)
2. **Offline runs:** export `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` (+ keep the same `HF_HOME`).
   The identical `SentenceTransformer("BAAI/bge-small-en-v1.5")` now loads from cache with zero network.
   Belt-and-suspenders at call site: `SentenceTransformer(name, cache_folder=os.environ["HF_HOME"]+"/hub")`
   — `local_files_only` is implied once offline vars are set.
   - sentence-transformers also honours `SENTENCE_TRANSFORMERS_HOME` and a `cache_folder=` arg, but
     standardizing on `HF_HOME` keeps embedder + any HF model on one cache.
- Versions present: `sentence-transformers 5.6.0`, `huggingface_hub 1.20.1`, `transformers 5.12.1` — all
  honour these vars (hf_hub 1.x is Xet-backed; the offline semantics above are from the 1.20.1 docs).

### 2. Ollama — local structured-JSON query parsing

Host status (probed): `ollama --version` → `0.5.7`; `curl -s localhost:11434/api/version` → `0.5.7`;
python client `ollama==0.6.2`. Daemon already running.

Recommended model for query→JSON parsing: **`llama3.2:3b`** (Meta, ~2GB disk, ~3–4GB VRAM; fast on the
4090 Laptop, plenty for parsing a search query). Pull once (online):
```bash
ollama pull llama3.2:3b        # one-time, network required  → flag as setup dependency
# alt: ollama pull qwen2.5:3b-instruct   (~1.9GB)
```
Already-present `llama3:latest` (8B) also works (I tested it) but is slower/larger; `deepseek-r1:*` are
reasoning models — avoid for JSON parsing.

Structured output via the python client (this exact pattern verified working on the host):
```python
from ollama import chat
from pydantic import BaseModel
from typing import Optional, Literal

class ParsedQuery(BaseModel):
    instrument: Optional[str] = None
    side: Optional[Literal["buy", "sell"]] = None
    metric: Optional[str] = None
    top_k: int = 10

resp = chat(
    model="llama3.2:3b",
    messages=[{"role": "user",
               "content": "show me the largest USD swap buy trades by notional"}],
    format=ParsedQuery.model_json_schema(),   # JSON-schema constrains the decoder
    options={"temperature": 0},               # deterministic; add "num_predict" cap if desired
)
pq = ParsedQuery.model_validate_json(resp.message.content)   # typed, validated
```
Notes: pass the JSON schema (a dict) to `format=`; `format="json"` is the looser legacy mode. Keep
`temperature=0` and tell the model to "respond in JSON only" for best schema adherence. Point the client
at a non-default host with `OLLAMA_HOST` / `ollama.Client(host=...)`. The model itself is stored under
`OLLAMA_MODELS` (default `~/.ollama/models`) — already local, no HF cache involved. For `make` the only
network step is the one-time `ollama pull`; everything after is offline against the local daemon.

### 3. FastAPI: static page + JSON endpoints, localhost-bound

`serve/model_server.py`:
```python
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

WEB = Path(__file__).resolve().parent.parent / "web"
STATE = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    from sentence_transformers import SentenceTransformer   # imported after HF_HOME is set in env
    STATE["embedder"] = SentenceTransformer("BAAI/bge-small-en-v1.5")
    # STATE["clf"] = load_tabicl(); STATE["index"] = lancedb.connect(...)
    yield
    STATE.clear()

app = FastAPI(lifespan=lifespan)

class SearchReq(BaseModel):
    query: str
    top_k: int = 10

@app.get("/")
def index():
    return FileResponse(WEB / "index.html")

@app.post("/search")
def search(req: SearchReq):
    # parse req.query via Ollama -> embed -> LanceDB search -> rerank
    return {"results": [], "parsed": {}}     # JSON: rows + provenance + per-channel scores

@app.post("/predict")
def predict(payload: dict):
    return {"prediction": None}              # TabICL inference

# mount LAST so it doesn't shadow the routes above
app.mount("/static", StaticFiles(directory=WEB, html=True), name="static")
```
Run (localhost only):
```bash
uvicorn serve.model_server:app --host 127.0.0.1 --port 8000
```
`--host 127.0.0.1` (not `0.0.0.0`) keeps it off the network. `web/index.html` fetches `POST /search`.
Define explicit routes before `app.mount(...)`; with `html=True` a mount serves `index.html` for dir URLs.

### 4. Makefile — one reproducible, idempotent, offline-after-warmup target

```makefile
SHELL        := /bin/bash
PROJECT      := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ENV          := tabcl
RUN          := conda run --no-capture-output -n $(ENV)
STAMP        := $(PROJECT)/.make
export HF_HOME := $(PROJECT)/.hfcache
HOST         ?= 127.0.0.1
PORT         ?= 8000
MODEL        ?= llama3.2:3b

.DEFAULT_GOAL := serve
.PHONY: setup warmup data embed index serve clean

# --- one-time ONLINE warm-up: HF model cache + Ollama model (network required) ---
warmup: $(STAMP)/warmup
$(STAMP)/warmup: | $(STAMP)
	$(RUN) python scripts/warmup_models.py      # downloads embedder into $$HF_HOME
	ollama pull $(MODEL)
	@touch $@

setup: $(STAMP)/setup
$(STAMP)/setup: environment.yml | $(STAMP)
	conda env list | grep -q '\b$(ENV)\b' || conda env create -f environment.yml
	@touch $@

# --- everything below runs OFFLINE once warmed up ---
data:  $(STAMP)/data
$(STAMP)/data: setup | $(STAMP)
	$(RUN) python -m app.ingest data/ ; touch $@

embed: $(STAMP)/embed
$(STAMP)/embed: data warmup | $(STAMP)
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(RUN) python -m app.embed ; touch $@

index: $(STAMP)/index
$(STAMP)/index: embed | $(STAMP)
	$(RUN) python -m app.build_index ; touch $@

serve: index
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	$(RUN) uvicorn serve.model_server:app --host $(HOST) --port $(PORT)

$(STAMP):
	@mkdir -p $@

clean:
	rm -rf $(STAMP) *.lancedb
```
- **Idempotent** via `$(STAMP)/<step>` sentinel files: re-running `make` only redoes steps whose inputs
  changed; `make serve` is the default and pulls the whole chain.
- **Conda in recipes:** `conda run --no-capture-output -n tabcl <cmd>` is the most portable (no per-line
  `source`/activate needed; each recipe line is its own shell otherwise). Alternative if you prefer literal
  activation: add `.ONESHELL:` and prefix recipes with
  `source $$(conda info --base)/etc/profile.d/conda.sh && conda activate $(ENV) &&`.
- **Offline boundary:** only `warmup` (and `setup`) touch the network. `embed`/`index`/`serve` export
  `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, so after one warm-up the box can be airgapped. Ollama runs
  against the already-pulled local model via the local daemon.

## Open questions / to verify

- Whether to auto-start/health-check the Ollama daemon from `make` (e.g. `curl -s localhost:11434/api/version`
  with a fallback `ollama serve &`) vs. assuming it's running — daemon lifecycle isn't yet decided.
- Exact embedder choice (bge-small vs MiniLM vs e5-small) is a RAG-quality call owned elsewhere; warm-up
  script just needs the final id. VRAM co-residency of embedder + TabICL + (3B Ollama model) on the 16GB
  4090 Laptop is plausible but should be measured under load.
- `conda env create` is slow/heavy for `setup`; a pinned lock (conda-lock or `environment.yml` + pinned
  pip) for byte-reproducible offline rebuilds is still open (carried from KB).
- Should the server pre-parse with Ollama synchronously on `/search` (adds 3B-model latency per query) or
  cache/short-circuit trivial queries — perf tradeoff untested.
- Server 0.5.7 vs client 0.6.2 mismatch worked in my test; confirm no schema-feature drift if the server is
  later upgraded.

## Sources
- [huggingface_hub environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) — authoritative defaults + semantics for `HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE` (cache-only, skips HEAD check), deprecation of `HF_HUB_ENABLE_HF_TRANSFER`.
- [transformers Installation (offline mode)](https://huggingface.co/docs/transformers/installation) — `TRANSFORMERS_OFFLINE=1`; `HF_HUB_OFFLINE` true if either var set.
- [SentenceTransformer API](https://www.sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html) — `cache_folder` / `SENTENCE_TRANSFORMERS_HOME` / `local_files_only`.
- [Ollama Structured Outputs (docs)](https://docs.ollama.com/capabilities/structured-outputs) + [blog](https://ollama.com/blog/structured-outputs) — `format=Model.model_json_schema()`, temperature 0, `model_validate_json`.
- [ollama/ollama (install.sh + model library)](https://github.com/ollama/ollama) — Linux install `curl -fsSL https://ollama.com/install.sh | sh`; llama3.2:3b / qwen2.5 sizes.
- [FastAPI StaticFiles reference](https://fastapi.tiangolo.com/reference/staticfiles/) — `app.mount(..., StaticFiles(directory=..., html=True))`; combine with `FileResponse` for `/`.
- Local host probe (2026-06-22): `ollama 0.5.7`/py `0.6.2`, hf_hub 1.20.1, transformers 5.12.1, sentence-transformers 5.6.0, fastapi 0.138.0, uvicorn 0.49.0, RTX 4090 Laptop 16GB; structured-output live test passed.
