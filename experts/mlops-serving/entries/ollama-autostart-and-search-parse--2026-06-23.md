---
topic: Ollama daemon auto-start/health for one-`make` offline + the `/search` double-parse refactor
expert: mlops-serving-expert
date: 2026-06-23
sources:
  - https://docs.ollama.com/faq
  - https://ollama.readthedocs.io/en/faq/
  - https://github.com/ollama/ollama/issues/11517
  - https://mljourney.com/how-to-run-ollama-as-a-linux-service-with-systemd/
  - https://www.dolpa.me/ollama-service-full-configuration-performance-manual/
  - https://fastapi.tiangolo.com/advanced/events/
confidence: high
---

# Ollama daemon auto-start/health + `/search` double-parse refactor

## Key takeaways
- **Ollama health probe = `GET /api/version` (or bare `GET /`) on `127.0.0.1:11434`.**
  Default bind is `127.0.0.1:11434`; override with `OLLAMA_HOST`. `GET /` returns
  "Ollama is running"; `/api/version` returns the version JSON. `/api/ps` lists loaded
  models + VRAM. These are the right cheap liveness checks for `make serve` (already used).
- **Three daemon-lifecycle patterns**, pick by how "managed" the host is:
  1. **systemd service** (`ollama.service`, the Linux installer default) — `Restart=always`,
     `After=network-online.target`; survives reboots. Best for node1 / a fixed dev box.
     Caveat: a known race (#11517) where it can be `inactive/dead` on boot but starts fine
     manually — mitigate with `After=network-online.target` + `Wants=network-online.target`.
  2. **On-demand spawn from `make`** — `ollama serve &` (or `nohup ollama serve
     >/.../ollama.log 2>&1 &`) **only if** the health probe fails, then poll `/api/version`
     until ready. Good for a laptop where you don't want a permanent service.
  3. **Soft health-check only (current TabCL behaviour)** — probe `/api/version`; if down,
     print a warning and let the parser degrade to **regex-only** (graceful, since the
     parser is regex-first; see below). Zero lifecycle management.
- **Recommendation for the one-`make` product:** keep the soft check as the floor, and add
  an **opt-in auto-start** in `make serve`/`warmup`: if `/api/version` fails AND `ollama` is
  on PATH, `ollama serve &` then **poll until `/api/version` is 200 (timeout ~30 s)** before
  continuing. Make it best-effort (never hard-fail the demo) and **never** leave a dangling
  daemon the user didn't expect — log the PID/log path. This matches the "offline, no
  external service dependency beyond Ollama" design rule while not silently degrading the
  LLM query parser. On node1, prefer the **systemd service** (it's the install default) over
  spawning from `make`.
- **The `/search` double-parse is already fixed on the `rag/` side — only the server still
  double-parses.** `rag/retrieval/pipeline.py` now exposes `return_parse=True`, a `parsed=`
  pass-through, and a `search_with_parse()` helper that parse **once** and returns
  `(results, parsed)`. The remaining work is a **one-line change in `serve/model_server.py`**
  to consume them (out of this expert's no-edit scope today, but trivially ready).

## Details

### Ollama lifecycle / health (current vs options)
Current `Makefile` (`serve` target) does the soft check:
```make
@curl -sf http://localhost:11434/api/version >/dev/null 2>&1 \
  || echo "[serve] WARNING: Ollama daemon not reachable on :11434 — query parsing falls back to regex..."
```
This is correct and offline-safe. Because the parser is **regex-first** (see parser note),
most queries never need Ollama at all, so "daemon down" only degrades the thin/purely-
semantic-query path. That's why a soft check has been acceptable.

If we upgrade to **auto-start**, the clean shape (still best-effort, never blocks the demo):
```sh
if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null; then
  command -v ollama >/dev/null && { nohup ollama serve >"$PROJECT/.make/ollama.log" 2>&1 & }
  for i in $(seq 1 30); do curl -sf http://127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done
fi
```
- `ollama serve` is the headless server entrypoint (distinct from the desktop app, which on
  macOS/Windows registers as a login item and auto-updates; on Linux it's the systemd
  service or a bare `ollama serve`). Default `127.0.0.1:11434`, override `OLLAMA_HOST`.
- `OLLAMA_KEEP_ALIVE` controls model residency (default **5 min** before unload; `-1` =
  keep loaded, `0` = unload immediately). For the demo, the default is fine — the 3B model
  loads on first `/search` LLM fallback and unloads after idle, keeping VRAM free for the
  trainer (consistent with the measured ~3.5 GB runner being lazy/transient).
- systemd path (node1): `systemctl edit ollama.service` to set
  `Environment="OLLAMA_HOST=127.0.0.1:11434"` / `OLLAMA_KEEP_ALIVE=...`; ensure
  `After=network-online.target` + `Wants=network-online.target` to dodge the boot race
  (#11517). The installer already creates this unit; no `ollama serve &` needed there.

### The `/search` double-parse — state and the clean refactor
**Observed flow today** (`serve/model_server.py::search`):
1. `parsed = parse_query(req.query, use_llm=req.use_llm)`  — parse #1, *for display*
   (surfaces `semantic_string` + `parsed_filters` to the web UI).
2. `rag_search(req.query, ..., use_llm=req.use_llm)` — inside
   `pipeline.RetrievalEngine.search`, `if parsed is None: parsed = parse_query(...)` →
   parse #2, *for retrieval*.

**Cost.** With the regex-first parser, a query that hits any precision filter (currency /
instrument / threshold / float-index / year / id) skips Ollama entirely, so both parses are
sub-millisecond — cheap but still redundant. The real penalty is the **thin / purely-
semantic query with `use_llm=True`**: it triggers the **Ollama 3B structured call (~7–14 s)
TWICE per `/search`** (deterministic `temperature=0`, so the two results agree — wasted, not
wrong). That doubled latency is the thing to kill.

**The fix is already wired on the producer side** (`rag/retrieval/pipeline.py`):
- `search(..., return_parse=True)` → returns `(results, parsed)`.
- `search(..., parsed=<ParsedQuery>)` → uses the caller's parse, skips the internal one.
- `search_with_parse(query, ...)` → convenience wrapper = parse once, return
  `(results, parsed)`. Its docstring explicitly states it's the drop-in for the server.

**Remaining one-line server change** (for whoever owns `serve/` — flagged, not done here):
replace the separate `parse_query(...)` + `rag_search(...)` with a single
```python
results, parsed = search_with_parse(req.query, k=req.k, use_tabicl=req.use_tabicl,
                                     use_reranker=req.use_reranker, device=device,
                                     use_llm=req.use_llm)
```
then build `semantic_string` / `parsed_filters` from the returned `parsed`. This halves the
worst-case Ollama work (one 3B call instead of two) and removes the consistency-by-luck
coupling. No behaviour change for regex-covered queries.
Note: `search_with_parse` does not yet forward `retrieval_mode`/`apply_filters`/`candidate_k`
— the server doesn't use those, so the swap is clean; if it ever needs them, call
`search(..., return_parse=True)` directly instead.

### FastAPI tie-in
The app already uses a `lifespan` context manager for lightweight startup (device probe,
index row count, checkpoint resolve) — the modern FastAPI pattern (the old
`@app.on_event("startup")` is deprecated). If we want the server itself to ensure Ollama is
up (rather than `make`), the **lifespan startup** is the natural place to run the best-effort
auto-start probe — but keeping it in `make serve` keeps the server pure and offline-agnostic,
which the current design notes explicitly prefer. Recommend keeping daemon lifecycle in the
Makefile, not the app.

## Open questions
- Auto-start policy: opt-in flag (`MAKE` var `OLLAMA_AUTOSTART=1`) vs always-try? Leaning
  opt-in on the laptop, systemd on node1. Decide before S8/S9 so node1 parsing is reliable.
- Should `make serve` ever *stop* a daemon it started (cleanup on Ctrl-C)? A spawned
  `ollama serve &` outlives `make`; document or trap it to avoid surprise background daemons.
- Tracking the one-line server swap to `search_with_parse` — owned by `serve/` (mlops) but
  the UI contract (`semantic_string`, `parsed_filters`) is now shared with the new
  frontend-webui-expert; coordinate so the JSON shape stays stable.

## Sources
- Ollama FAQ (server `ollama serve`, default `127.0.0.1:11434`, `OLLAMA_HOST`,
  `OLLAMA_KEEP_ALIVE`, `/api/version`, `/api/ps`, preloading): https://docs.ollama.com/faq ,
  https://ollama.readthedocs.io/en/faq/
- ollama/ollama #11517 (systemd inactive-on-boot race; network-online.target fix):
  https://github.com/ollama/ollama/issues/11517
- "Run Ollama as a Linux service with systemd" (unit file, Restart=always, systemctl edit):
  https://mljourney.com/how-to-run-ollama-as-a-linux-service-with-systemd/
- Ollama service full configuration manual (health endpoints `/api/ps`, `/`, env vars):
  https://www.dolpa.me/ollama-service-full-configuration-performance-manual/
- FastAPI lifespan events (modern startup vs deprecated on_event): https://fastapi.tiangolo.com/advanced/events/
- TabCL code grounded in-repo: rag/retrieval/pipeline.py (return_parse/parsed/search_with_parse),
  rag/query/parser.py (regex-first, Ollama fallback ~7–14 s), serve/model_server.py (double parse), Makefile (soft health check).
