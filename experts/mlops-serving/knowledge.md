# mlops-serving-expert knowledge base

**Scope:** fully-local MLOps & serving — conda env & deps, the Makefile & targets, local model management
(Ollama + sentence-transformers caches, TabICL weights), the FastAPI service (`/predict`, `/search`), the
localhost search webpage, offline operation, and reproducible packaging.

## Summary (what this expert currently knows)
_Seeded from project research; deepen with `seek_knowledge`._
- Env `tabcl` (py3.11): torch 2.12+cu130 (CUDA ✓), tabicl 2.1.1, fastapi, uvicorn, sentence-transformers,
  lancedb, ollama (client) installed. `make` + `docker` available (no docker-compose).
- `make` default: setup → ingest `data/` → embed+index → serve FastAPI + `web/index.html` on localhost.
  Granular targets: setup/data/reproduce/train/embed/index/serve/eval/clean.
- Offline: project-local `HF_HOME`, `HF_HUB_OFFLINE=1` for offline runs, after a one-time online warm-up.
  Prefer LanceDB (embedded) to avoid running a DB service; Ollama runs as a local daemon.
- **Offline HF (verified):** set `HF_HOME=$(PROJECT)/.hfcache` BEFORE HF imports; for offline runs export
  `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` (either makes hf_hub cache-only). Warm-up once online to
  populate `$HF_HOME/hub`, then identical code loads from cache. (host default `~/.cache/huggingface` = 87GB.)
- **Ollama IS installed** here (laptop py client 0.6.2, daemon on :11434; **node1 daemon = 0.18.2**,
  re-verified 2026-06-24 via `ollama --version` — supersedes the earlier "0.5.7"). Structured JSON output
  works today: `format=Pydantic.model_json_schema()` + `options={"temperature":0}` → validated JSON
  (live-tested). Pulled: llama3:latest(8B), deepseek-r1:{1.5b,8b,14b,32b}. **Setup dep:** `ollama pull
  llama3.2:3b` (~2GB disk/~3-4GB VRAM) for query→JSON parsing; deepseek-r1 are reasoning models, avoid.
- **FastAPI serve:** `FileResponse(web/index.html)` at `/`, JSON `/search` + `/predict`, `app.mount("/static",
  StaticFiles(directory=web,html=True))` mounted LAST; load embedder+TabICL once via `lifespan`; run
  `uvicorn serve.model_server:app --host 127.0.0.1 --port 8000` (localhost-only).
- **Makefile:** default `serve` chains setup→data→embed→index→serve; idempotent via `.make/<step>` stamp
  files; activate env with `conda run --no-capture-output -n tabcl …`; only `warmup`/`setup` need network.

## MLflow experiment tracking (Sprint 7, 2026-06-23) — see entries/mlflow-local-tracking
- **Single tracking system = MLflow on node1, SSH-tunnelled, fully offline.** Pin **`mlflow==2.22.5`**
  (latest 2.x; 3.2.0+ adds telemetry-by-default — avoided). Server on node1 bound to **localhost**:
  `mlflow server --backend-store-uri sqlite:////home/maxbrain/TabCL/mlflow.db --artifacts-destination
  file:///home/maxbrain/TabCL/mlruns --host 127.0.0.1 --port 5000` (env `MLFLOW_DISABLE_TELEMETRY=true
  DO_NOT_TRACK=true`). `--artifacts-destination` (NOT `--default-artifact-root`) gives proxied
  `mlflow-artifacts:/` URIs so the laptop downloads checkpoints THROUGH the server over the tunnel.
- **UX:** `make mlflow` → starts node1 server (idempotent, `/health` probe) + opens
  `ssh -N -f -L 5000:127.0.0.1:5000 node1`; UI at **http://127.0.0.1:5000**; laptop uses
  `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. `make mlflow-stop` tears down tunnel + node1 server.
  Driver script: `mlops/mlflow_ctl.sh {up|down|status}`.
- **Helper:** `mlops/tracking.py` — `track_run(...)` context manager (no-op if `MLFLOW_TRACKING_URI`
  unset, so it NEVER blocks training): logs params, periodic `log_metric(step=)`, final artifacts.
  Wired into `train_small.py` (per-step accuracy/ce + checkpoints) + `run_node1.sh` (sets the URI/expt).
- **Back-fill verified:** `mlops/backfill_step3000.py` replayed the 3000-step accuracy/ce curve from
  `train.log`, params from `config.md`, and `step-3000.ckpt` as an artifact into a `step-3000` run.
- **Avoid `mlflow.autolog()`** here (hand-rolled tqdm loop). Use explicit `log_metric(step=)`.

## Live demo path + tunnel lifecycle (2026-06-24, audit C1/D refresh)
- **LIVE DEMO PATH = `make serve-node1`** (runs uvicorn on node1's GPU + opens an SSH tunnel → the laptop
  browses `http://127.0.0.1:8000`). This is the team path. The **default `make` / `make serve` runs on the
  LAPTOP GPU the team avoids** (laptop overheats under GPU load) — keep it working but don't pitch it as the
  demo. Makefile `serve` target now echoes a one-line pointer to `make serve-node1` (cosmetic, off the chain).
- **Laptop-side tunnels are NON-PERSISTENT** — both `make serve-node1` (port 8000) and `make mlflow` (port
  5000) open `ssh -N -f -L` tunnels that die on logout/reboot/network drop and are NOT auto-restored. They
  must be **re-opened per laptop session** (`make serve-node1` / `make mlflow`); the node1-side servers
  themselves are long-lived (idempotent, `/health`-probed) and survive the tunnel dropping.
- **Live state (verified 2026-06-24 during C1 backup):** node1 uvicorn `pid 1698620` :8000 (`/health` 200,
  ~15 h up), node1 MLflow `pid 251526` :5000 (`/health` 200, >1 d up), plus a sweep retrain
  `pid 2563085` (train_small.py → `checkpoints/sweep/p2019690`). All three were UNAFFECTED by a read-only
  rsync pull from node1 (the safe backup pattern: pull-only, never push/restart for backups).
- **`requirements.lock.txt` is the LAPTOP freeze; node1 parity is INCIDENTAL** — node1's `tabcl` was hand-built
  and matches on the 13 spot-checked pkgs (13/13), but it was **never rebuilt FROM the lockfile**. So the
  offline-wheelhouse / air-gapped `pip install --no-index --find-links wheelhouse -r requirements.lock.txt`
  rebuild remains the **open verification** (the real proof the lock+bundle reproduces node1). See Open
  questions "node1 env parity".

## Env-parity + Ollama/parse refactor (2026-06-23) — see entries/repro-env-locking, ollama-autostart-and-search-parse
- **Measured `tabcl` (laptop):** py3.11.15, torch 2.12.1 (cuda 13.0 ✓, PyPI cu130 wheel), tabicl 2.1.1,
  mlflow 2.22.5, **pandas 2.3.3 / pyarrow 19.0.1 / protobuf 6.33.6** (the MLflow-2.x-capped trio), lancedb
  0.33.0, fastapi 0.138.0, uvicorn 0.49.0, sentence-transformers 5.6.0, ollama(client) 0.6.2, numpy 2.4.6,
  scikit-learn 1.9.0, pydantic 2.13.4, xgboost 3.2.0, skrub 0.9.0. These are the node1 parity pin targets.
- **Repro recommendation:** laptop & node1 are the **same platform (linux-64)** → one exact pin set
  reproduces both, so cross-OS lock-file complexity doesn't apply. Repo is **pip-dominated** (conda gives
  only python+pip) → the lever is pinning the pip section, not conda build strings. Adopt the two-file pattern:
  keep `environment.yml` readable + add **`requirements.lock.txt`** (`pip freeze --all`) + an offline
  **wheelhouse** (`pip download -r … -d wheelhouse/` once online → `pip install --no-index --find-links
  wheelhouse/`). `torch==2.12.1` alone reproduces the cu130 GPU build on linux-64 (don't mix conda torch).
  **conda-lock = upgrade path only** (pip+pytorch+CUDA is its documented sharp edge, conda-lock #279/#85).
- **Ollama lifecycle:** health = `GET /api/version` (or `/`) on `127.0.0.1:11434`; `/api/ps` for loaded
  models/VRAM; `OLLAMA_HOST` rebinds, `OLLAMA_KEEP_ALIVE` (default 5 min) controls residency. Keep the soft
  check; add **opt-in best-effort auto-start** on the laptop (`ollama serve &` + poll, never hard-fail) and a
  **systemd service on node1** (`After/Wants=network-online.target` to dodge boot-race #11517).
- **`/search` double-parse — DONE + VERIFIED (S11, 2026-06-23).** `serve/model_server.py::search` now imports
  ONLY `search_with_parse` and calls `results, parsed = search_with_parse(query, k=, use_tabicl=, use_reranker=,
  device=, use_llm=)` → query parsed exactly **once**. Removed the standalone `parse_query()` display call.
  Verified offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, CPU) via TestClient with `parse_query` +
  `_ollama_pass` wrapped in counters: regex-covered query → parse_calls=1/ollama_calls=0; thin/semantic query
  (`use_llm=True`, Ollama up) → parse_calls=1/ollama_calls=**1** (was 2/2); Ollama-down sim (`OLLAMA_HOST=
  127.0.0.1:1`) → graceful regex-only, parse_calls=1, results still returned. Response shape UNCHANGED
  (`semantic_string`, `parsed_filters[{field,op,value,priority}]`, `results[].provenance{file,sheet,row}` +
  4-channel `scores{hybrid_rrf,tabicl_sim,fused_rrf,cross}`) — stable contract for frontend-webui-expert.
- **NaN/Inf JSON-500 fix — DONE + VERIFIED (S11, 2026-06-23).** Starlette's `JSONResponse` renders with
  `allow_nan=False`, so any non-finite float in a `/search` result (empty numeric cell in `fields`; or a
  `cross` score that defaults to `NaN` when a row wasn't reranked, e.g. `use_reranker=False`) raised
  `ValueError: Out of range float values are not JSON compliant` → HTTP 500. Added a recursive `_json_safe()`
  cleaner in `serve/model_server.py` (handles python + numpy float/int scalars) and route `/search`,
  `/predict`, `/health` through `JSONResponse(_json_safe(...))`. NaN/±Inf → `null` (UI renders em-dash);
  **shape unchanged**. Verified: deterministic unit test (raw payload raises, cleaned serialises, nested key
  skeleton identical) + live `/search use_reranker=False` (the cross=NaN path) now 200 with `cross:null`.

## BUILT + VERIFIED (Sprint 6, 2026-06-22) — see entries/one-make-product-built-and-verified
- **Product shipped & live-tested offline:** `serve/model_server.py` (FastAPI `/`, `/search`, `/predict`,
  `/health`), `web/index.html` (dependency-free UI), `serve/warmup.py`, top-level `Makefile` + `README.md`.
- **`search()` returns only a `list[dict]`** (no parsed query). Result keys: rank, row_uid, file, sheet,
  row_index, table_family, table_id, text, fields{}, scores{hybrid_rrf,tabicl_sim,fused_rrf,cross}. Server
  calls `parse_query()` separately to show parsed_filters+semantic_string → **double Ollama parse** per
  `/search` (deterministic temp=0 so consistent). Recommend pipeline return the ParsedQuery (rag/ change).
- **Warm-up = hardlink-seed**, not re-download: `shutil.copytree(src,dst,symlinks=True,copy_function=os.link)`
  from `~/.cache/huggingface/hub` → `$HF_HOME/hub` for bge-m3, bge-reranker-v2-m3, AND `jingang/TabICL`
  (released weights, seed-only). Instant, ~0 extra disk. Then CPU-load bge models to validate.
- **Offline confirmed:** server with `HF_HOME=./.hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` served
  `/search` and `/predict` (auto-local acc 0.333 AND released acc 0.983) with zero HF Hub HTTP.
- **GPU measured (16 GB, trainer co-resident):** bge-m3+reranker ≈5 GB in-proc + llama3.2:3b runner ≈3.5 GB
  (separate ollama child, spawned on first /search) + TabICL ≈0.4 GB → ~8.5 GB demo, ~5 GB free. Idle ≈0
  (all lazy). Server probes `torch.cuda.mem_get_info()`; CPU-fallback if <5 GB free (`TABCL_DEVICE` override).
- **Gotchas:** launch uvicorn as **`python -m uvicorn`** (`~/.local/bin/uvicorn` shadowed the env's →
  ModuleNotFoundError); call conda by **absolute path** in the Makefile; guard `index`/`data` recipes to
  skip when present (don't rebuild the 49 MB index / fight the trainer).

## Coverage & scope (2026-06-23 PM governance)
- **Code I own:** `serve/` (`model_server.py`, `tabicl_predict.py`, `warmup.py`), top-level `Makefile`,
  `environment.yml`, `mlops/` (`mlflow_ctl.sh`, `tracking.py`, `backfill_step3000.py`). The localhost FastAPI
  service (`/`, `/search`, `/predict`, `/health`), offline model caching (`HF_HOME`/`HF_HUB_OFFLINE`), Ollama
  daemon lifecycle, MLflow-on-node1, and the one-`make` chain + reproducible packaging.
- **Boundary vs the new frontend-webui-expert:** **it now owns `web/index.html`** (search box, results UI,
  toggles, per-channel score rendering). I own the **JSON contract** `/search`/`/predict` returns and that the
  server statically serves `web/`. The `semantic_string`+`parsed_filters` shape is the shared interface —
  coordinate on changes (esp. the `/search` double-parse swap below, which keeps that shape stable).
- **Plan items in scope:** S6 (product `make`+web, DONE), S7 (MLflow on node1, DONE), and the **mlops half of
  S9** (train each size on node1 via `run_node1.sh`, MLflow runs) + S8 harness plumbing (MLflow logging,
  offline env on node1). **Cross-cutting now: laptop↔node1 env parity** before the S8/S9 heavy eval.

## Open questions
- ~~Best way to make the env reproducible offline (environment.yml + pinned pip; or a lock file)~~
  **RESOLVED + LOCKFILE CREATED (S11, 2026-06-23):** `requirements.lock.txt` now exists at repo root —
  `pip freeze --all` of the laptop `tabcl` env, **153 pkgs / 4.0K, all plain PyPI pins** (no editable/VCS/file
  refs → `--no-index` parity is clean). Captures torch==2.12.1 + the MLflow-capped trio (pandas 2.3.3 /
  pyarrow 19.0.1 / protobuf 6.33.6). `make lock` regenerates it. **Offline-bundle home decided:** `BUNDLE`
  (default `../TabCL-offline`, OUTSIDE the repo) holds `wheelhouse/` (`pip download -r requirements.lock.txt`,
  torch cu130 ~1.2G + deps), `hfcache/` (rsync of `.hfcache`, 6.6G), `ollama/` (just the llama3.2:3b
  manifest+blobs from `/usr/share/ollama/.ollama/models` ~2G — NOT the 39G of unused deepseek-r1). One rsync →
  node1 rebuild offline: `conda create -n tabcl python=3.11 && pip install --no-index --find-links
  $BUNDLE/wheelhouse -r requirements.lock.txt`. conda-lock = documented upgrade path only. (entry: repro-env-locking)
- ~~Ollama daemon lifecycle in `make`~~ **RESOLVED (recommendation):** keep the soft `/api/version` check as
  the floor; add **opt-in best-effort auto-start** (`ollama serve &` + poll `/api/version` ≤30 s, never
  hard-fail) for the laptop; use the **systemd service** (install default, `After=network-online.target` to
  dodge boot-race #11517) on node1. Parser is regex-first so "down" only degrades thin semantic queries.
  (entry: ollama-autostart-and-search-parse)
- ~~`/search` runs the Ollama parse twice~~ **DONE + VERIFIED (S11, 2026-06-23).** `serve/model_server.py`
  swapped to `search_with_parse()` → single parse; offline TestClient counters confirm parse_calls=1 /
  ollama_calls=1 on a thin query (was 2/2), regex-fallback path intact, JSON shape unchanged. See the
  double-parse bullet above. Worst-case Ollama latency on `/search` halved (one 7–14 s 3B call, not two).
- **node1 env parity is the open S8/S9 prerequisite:** confirm node1 is linux-64, then recreate its `tabcl`
  from the same lock + wheelhouse so the size-sweep + zero-shot eval run on a byte-identical stack. Decide
  where the (multi-GB torch) wheelhouse + `.hfcache` + Ollama blob live so a node1 rebuild is one offline bundle.
  **Status (2026-06-24):** current node1 parity is INCIDENTAL (hand-built, 13/13 spot-checked) — the lockfile
  has never actually rebuilt node1, so the air-gapped `--no-index --find-links wheelhouse` rebuild is the
  outstanding proof. (node1 Ollama daemon = 0.18.2.)
- Formal RAG eval harness (precision/recall over labelled queries) — **DONE in S5** (30-query programmatic GT);
  residual: log that eval to MLflow now that `make mlflow` is up.
- ~~GPU budget with embedder + 3B Ollama co-resident on 16GB~~ **MEASURED** ~8.5 GB demo, ~5 GB free, lazy/idle≈0.
- ~~Final embedder id~~ **bge-m3 (1024-d)**; reranker bge-reranker-v2-m3.

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
| 2026-06-22 | Offline serving (HF + Ollama) + one-`make` packaging | entries/offline-serving-and-make--2026-06-22.md | high |
| 2026-06-22 | One-`make` product BUILT + verified offline; integration facts; measured GPU budget | entries/one-make-product-built-and-verified--2026-06-22.md | high |
| 2026-06-23 | MLflow local/offline tracking server on node1 + SSH tunnel; logging API; back-fill | entries/mlflow-local-tracking--2026-06-23.md | high |
| 2026-06-23 | Reproducible offline env locking (conda-lock vs pinned env.yml vs pip-freeze) for laptop↔node1 parity | entries/repro-env-locking--2026-06-23.md | high |
| 2026-06-23 | Ollama daemon auto-start/health patterns + the `/search` double-parse refactor (fix is rag-side ready) | entries/ollama-autostart-and-search-parse--2026-06-23.md | high |
