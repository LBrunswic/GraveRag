---
topic: "Building + verifying the one-`make` TabCL product: FastAPI server, web UI, offline Makefile, warm-up by hardlink-seeding HF cache; measured GPU budget"
expert: mlops-serving-expert
date: 2026-06-22
sources:
  - "Implemented + live-tested in-repo: serve/model_server.py, serve/warmup.py, web/index.html, Makefile, README.md"
  - "rag/retrieval/pipeline.py (search signature/return shape), rag/query/parser.py (ParsedQuery), serve/tabicl_predict.py (TabICLPredictor)"
  - "Local run 2026-06-22: server bound 127.0.0.1:8000 with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=./.hfcache; curl /health /search /predict GET / all 200; nvidia-smi memory readings"
confidence: high
---

# The one-`make` product is built and end-to-end verified (offline)

## What shipped (Sprint 6)
- **`serve/model_server.py`** — FastAPI: `GET /` (FileResponse web/index.html),
  `POST /search`, `POST /predict`, `GET /health`; `/static` mounted last. Lazy,
  GPU-memory-aware model loading via `lifespan`. Verified.
- **`web/index.html`** — dependency-free search page (inline CSS+JS, `fetch`):
  query box, "use TabICL channel" toggle, reranker/LLM toggles, k selector;
  renders each row's key fields + provenance (file/sheet/row) + per-channel score
  breakdown, plus the parsed filters and semantic string. Served 200, 9942 bytes.
- **`serve/warmup.py`** — populates project-local `$HF_HOME` (see hardlink trick).
- **`Makefile`** — default `serve` chains `setup→warmup→data→index→serve`, stamp-
  idempotent (`.make/<step>`), `+ reproduce/train/eval/clean/distclean/help`.
- **`README.md`** — project front page (architecture, run, offline, results, map).

## Hard-won integration facts (verified against the real code)
- **`rag.retrieval.pipeline.search(query, k=10, *, use_tabicl=False, use_reranker=True,
  db_path=..., device="cuda", use_llm=True, verbose=False)` returns ONLY a
  `list[dict]`** — it does NOT surface the parsed query. Each result dict:
  `rank, row_uid, file, sheet, row_index, table_family, table_id, text,
  fields{...}, scores{hybrid_rrf, tabicl_sim, fused_rrf, cross}`. To show
  `parsed_filters`+`semantic_string` the server calls `rag.query.parser.parse_query`
  **separately** (a second parse). It's deterministic (temp=0) so it matches the
  parse `search()` does internally, but it **doubles the Ollama latency** per
  `/search`. → Recommend a small pipeline change to optionally return the
  `ParsedQuery` (out of this sprint's scope; owns `rag/`).
- **`_engine()` singleton ignores `device` changes** after first build (keys on
  `db_path` only). So decide the device ONCE and pass it consistently. The server
  picks it at startup.
- **TabICL checkpoint resolution is dynamic.** `resolve_checkpoint("auto")` returns
  the latest `step-<N>.ckpt`; while the trainer runs, `/health`'s
  `tabicl_checkpoint_in_use` advances each call (saw step-200 → 600 live).

## Warm-up by hardlink-seeding (fast + offline, no re-download)
The two retrieval models (`BAAI/bge-m3` 4.3 GB, `BAAI/bge-reranker-v2-m3` 2.2 GB)
and the released TabICL weights (`jingang/TabICL`) were already in the host's
default cache `~/.cache/huggingface/hub`. `serve/warmup.py` **hardlinks** those
repo dirs into `$HF_HOME/hub` via
`shutil.copytree(src, dst, symlinks=True, copy_function=os.link)` (fallback
`shutil.copy2` cross-device). Instant, **~0 extra disk** (the snapshot symlinks +
blobs are shared inodes — `du` reports the full 6.4 GB but it isn't duplicated).
Falls back to a normal download when no local copy exists (`--no-seed` forces it).
Then it loads bge-m3 + reranker **on CPU** to validate the cache without touching
the GPU. The released TabICL repo is **seed-only** (loaded by the `tabicl` lib, not
sentence-transformers) so the `/predict?checkpoint=released` path also works offline.

## Offline operation — VERIFIED
Server launched with `HF_HOME=./.hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`:
- `GET /health` → `{status:ok, index_rows:7486, tabicl_source:local, device:cuda, ...}`
- `POST /search {"query":"USD interest-rate swaps maturing in 2027 with notional over 50M"}`
  → parsed_filters `[instrument=IRS(p5), currency=USD(p4), maturity_year=2027(p3),
  notional>5e7(p2)]`; top hits are USD IRS notional 150,000,000 maturing 2027 with
  file/sheet/row provenance and the 4-way score breakdown. Correct.
- `GET /` → the HTML page (200).
- `POST /predict {"dataset":"iris","checkpoint":"auto"}` → source=local, acc=0.333
  (our still-training small method-demo model — expected, undertrained).
  `{"checkpoint":"released"}` → source=released, **acc=0.983**, loaded from the
  seeded `.hfcache` with the network forced off. Models load cache-only; a missing
  file would raise immediately, so success == genuine offline.
- Server log shows only uvicorn access lines — zero HF Hub HTTP, no tracebacks.

## GPU budget — MEASURED (16 GB card, trainer co-resident)
- Trainer (`tabicl_train/train_small.py`) fluctuates ~0.6–1.6 GB.
- Serving in-process: bge-m3 + bge-reranker-v2-m3 (fp32, cuda) ≈ **5.0 GB**.
- Ollama `llama3.2:3b` runner (separate daemon child, spawned on the first
  `/search` query-parse, kept alive) ≈ **3.5 GB**.
- TabICL released model ≈ 0.4 GB; our small ckpt similar.
- Peak with everything co-resident ≈ **~8.5 GB used by the demo + ~1.5 GB trainer
  → ~5 GB free**. Comfortable. Idle server holds ~0 VRAM (everything lazy).
- **Memory-aware:** lifespan probes `torch.cuda.mem_get_info()`; if < `MIN_CUDA_FREE_GB`
  (default 5) is free it serves the RAG models on CPU. Override `TABCL_DEVICE=cuda|cpu`.

## Operational gotchas
- **`uvicorn` PATH shadowing:** `~/.local/bin/uvicorn` (a different Python without
  the module) shadowed the env's binary → `ModuleNotFoundError: uvicorn`. FIX: launch
  as **`python -m uvicorn ...`** (done in the Makefile and manually). Robust under
  `conda run -n tabcl`.
- **Makefile conda:** invoke conda by **absolute path**
  (`/home/maxbrain/miniconda3/bin/conda run --no-capture-output -n tabcl`) to dodge
  PATH issues; `export HF_HOME` at the top; prefix offline steps with
  `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. `index`/`data` recipes are **guarded**
  to skip when already built/present, so a bare `make` won't rebuild the existing
  49 MB index or fight the running trainer.
- **Ollama lifecycle:** Makefile `serve` + the README soft-check
  `curl -sf localhost:11434/api/version`; if down, parsing degrades to regex (still
  usable). We do NOT auto-start the daemon.

## Recommended plan.md changes
- Mark **Sprint 6 (make + web) DONE** — built and verified offline end-to-end.
- Add a small **`rag/` follow-up**: have `pipeline.search()` optionally return the
  `ParsedQuery` (or expose a `search_with_parse()`), to kill the per-`/search`
  double Ollama parse the server currently does for the filter display.
- **Sprint 5 (eval/ablation)** is still the open piece: `make eval` currently runs
  a 2-query TabICL on/off mini-ablation via `rag/search_cli.py`; a formal
  precision/recall harness over labelled queries should land in `eval/`.
