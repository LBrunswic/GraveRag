# TabCL — hybrid tabular RAG over a spreadsheet corpus, packaged behind one `make`

TabCL is a fully-local, offline-capable system that lets you **free-text search a
corpus of messy financial/legal spreadsheets** and get back ranked rows with full
provenance (file / sheet / row) and a per-channel score breakdown. It pairs a
**hybrid retrieval pipeline** (dense + lexical + cross-encoder rerank) with an
**ablatable TabICLv2 channel** that exploits *within-table* structure, plus a
local LLM that turns a query into precise structured filters — and a **grounded
chatbot** you can point at your own folder of spreadsheets.

```bash
make            # setup → warmup → data → index → serve  (the whole demo)
                # opens a search webpage at http://127.0.0.1:8000
```

After a one-time online **warm-up** (model downloads), every later run works with
the network down.

---

## The five end-to-end procedures

Everything is packaged as a `make` target. Each procedure below is a
copy-pasteable recipe; the rest of this README is reference detail.

| # | Goal | One command |
|---|---|---|
| 1 | **Get the repo working locally** | `make` |
| 2 | **Train TabICL from scratch** | `make train` |
| 3 | **Download all datasets** (for offline use) | `make datasets` |
| 4 | **Deploy the chatbot over your folder** | `make chat DATA=/my/folder` |
| 5 | **Run the benchmarks** | `make reproduce` and `make eval` |

Two cross-cutting prerequisites apply to every procedure:

- **conda** — the `tabcl` environment is auto-created from `environment.yml` the
  first time you run any target (`make setup` does it explicitly).
- **Ollama** — the local daemon (`ollama serve &`) powers the query parser and the
  chatbot. If it is down, search still works (the parser degrades to regex) and
  the chatbot answers "insufficient context" instead of guessing.

The single networked step is **`make warmup`** (model downloads). It is run
automatically by `make`; everything after it is offline.

---

### Procedure 1 — get the repository working locally

```bash
# 0. (once) install the conda + ollama prerequisites if you don't have them:
#    https://docs.conda.io/en/latest/miniconda.html   https://ollama.com/download
ollama serve &                 # start the local LLM daemon (leave it running)

# 1. one command does setup → warmup → data → index → serve:
make
```

`make` runs, in order:

1. **`make setup`** — create/verify the `tabcl` conda env from `environment.yml`
   and import-check the core deps (torch, fastapi, lancedb, sentence-transformers,
   tabicl, ollama). *Networked only if the env is missing.*
2. **`make warmup`** — **the one networked step**: download `bge-m3` and
   `bge-reranker-v2-m3` into a project-local cache (`./.hfcache`) and
   `ollama pull llama3.2:3b`. After this the box can be airgapped.
3. **`make data`** — generate the synthetic trading-floor corpus + fetch a small
   real EDGAR sample (skips whatever is already present).
4. **`make index`** — build the LanceDB hybrid index (skips if already built).
5. **`make serve`** — launch FastAPI + the web UI on `127.0.0.1:8000`.

Then open **http://127.0.0.1:8000** and search, e.g.:

> `USD interest-rate swaps maturing in 2027 with notional over 50M`

The page shows the parsed filters, the semantic string, and each result's key
fields + provenance + per-channel scores. A "use TabICL channel" toggle and a `k`
selector let you ablate live.

**Verify it came up:**

```bash
curl -s http://127.0.0.1:8000/health | python -m json.tool
# → {"status":"ok","index_rows":7492,"device":"cuda", ...}
```

> **16 GB-GPU note:** the server probes free VRAM at startup and falls back to CPU
> for the RAG models when little is free (e.g. a training job is running), so the
> demo always works. Force it with `make serve TABCL_DEVICE=cuda` (or `cpu`).

---

### Procedure 2 — train the TabICL model from scratch

This trains a **scaled-down TabICLv2-architecture model** (~2.57M params, vs
~27.6M for the released weights) from scratch on the `mix_scm` synthetic SCM
prior. It is an explicit **method demo** of the train-from-scratch pipeline — for
real accuracy use the released weights (the default for `/predict`).

```bash
# quick pipeline smoke test first (~50 steps, a couple of minutes):
make train TRAIN_ARGS="--smoke"

# the real bounded run (default max_steps 3000 ≈ 2 h on an RTX 4090, ~3.7 GB VRAM):
make train

# override any underlying trainer flag (forwarded to the real trainer):
make train TRAIN_ARGS="--max_steps 6000 --lr 2e-4"

# generate the synthetic prior on the GPU (faster) instead of CPU:
make train TRAIN_ARGS="--prior_device cuda"
```

Checkpoints are written to `tabicl_train/checkpoints/step-<N>.ckpt` (a permanent
one every 1000 steps; the last 5 temporary ones kept). For long runs, launch in
the background and tail the log — see **`tabicl_train/README.md`** for the
monitor/`nvidia-smi` recipes and **`tabicl_train/config.md`** for the exact
resolved config, the `col_feature_group` gotcha, and measured step-times.

**Hand-off to serving.** The serving layer loads `checkpoint="auto"`: the latest
local `step-<N>.ckpt` if present, else the released weights. So after training,
restart the server and confirm it picked up your checkpoint:

```bash
make serve                                       # restart
curl -s http://127.0.0.1:8000/health | python -m json.tool
# → "tabicl_source": "trained"   (was "released")
#   "tabicl_checkpoint_in_use": ".../tabicl_train/checkpoints/step-3000.ckpt"
```

> Compute tip: training is heavy. If your laptop overheats under sustained GPU
> load, run `make train` on a desktop GPU box instead (it is a plain command — no
> server involved).

---

### Procedure 3 — download the datasets

`make datasets` fetches **everything a fresh machine needs**, so you can then go
fully offline:

```bash
make datasets
```

It downloads, in one step:

- the **RAG corpus** — the synthetic trading-floor spreadsheets (generated
  locally, deterministic with `--seed 42`) plus a small license-clean **real**
  sample from SEC EDGAR (best-effort; degrades to synthetic-only if offline);
- the **OpenML benchmark datasets** used by `make reproduce` (cached via
  scikit-learn so the benchmark itself needs no network).

To fetch only the RAG corpus (no benchmark sets), use `make data`. Everything is
cached on disk; subsequent `make` runs skip what is already present.

```bash
ls data/synthetic/*.xlsx        # 24 workbooks, 36 tables, 7,492 rows
ls data/real_sample/            # the EDGAR sample (if the fetch succeeded)
cat data/MANIFEST.md            # full provenance + counts
```

---

### Procedure 4 — deploy the chatbot over a folder of your choosing

The chatbot is a **grounded terminal REPL**: ask questions in natural language
and get answers **extracted verbatim from your rows**, each with a citation
(`file · sheet · row`). It runs entirely on **localhost** — no server, no ports.

```bash
# point it at ANY folder of spreadsheets; it indexes that folder once, then chats:
make chat DATA=/path/to/your/spreadsheets

# or chat over the bundled demo corpus:
make chat
```

What happens: the folder is indexed **once** into its own isolated index
(`rag/index/chat_<foldername>`) — it never touches the demo corpus and never
generates synthetic data — then a REPL opens:

```
[chat] grounded over rag/index/chat_my-sheets (1,204 rows). Ask a question; Ctrl-D to exit.
[chat] model=llama3:latest  k=8  tabicl=False

> What is the notional of trade SWP-0001?
50,000,000 USD
  [1] blotter_2024.xlsx · Trades · row 12
```

Useful knobs:

```bash
make chat DATA=/my/folder REBUILD=1            # force a re-index of the folder
make chat DATA=/my/folder CHAT_ARGS="--tabicl -k 12"   # pass flags to the REPL
make chat DATA=/my/folder CHAT_MODEL=llama3.2:3b       # reuse the already-pulled model
```

**Prerequisites.** The chatbot needs Ollama running with a chat model pulled. The
default chat model is `llama3:latest` (larger/better than the parser's
`llama3.2:3b`); pull it once, or reuse the warm-up model with the
`CHAT_MODEL=llama3.2:3b` knob above:

```bash
ollama serve &
ollama pull llama3:latest        # the default chatbot model
```

If Ollama is unreachable the REPL still runs, but answers report "insufficient
context" rather than guessing — the same grounded contract as the `/chat` HTTP
endpoint.

**Scripted / one-shot use.** Skip the REPL and pipe a single question (handy for
scripts) by calling the CLI directly:

```bash
conda run -n tabcl python -m rag.chat_cli \
  --db rag/index/chat_my-sheets "What is the notional of trade SWP-0001?"
```

---

### Procedure 5 — run the benchmarks

Two benchmarks, two commands:

```bash
# A) TabICLv2 reproduction — directional headline-claim check on 8 OpenML datasets
make reproduce

# B) RAG mini-ablation — the swap query WITH vs WITHOUT the TabICL channel
make eval
```

**`make reproduce`** ranks the released TabICLv2 weights (no per-dataset tuning)
against tuned-default sklearn baselines, by a single primary metric per dataset
(ROC-AUC / balanced accuracy / R²), and averages the ranks. Knobs:

```bash
make reproduce BENCH_ARGS="--subsample 3000"          # smaller/faster
make reproduce BENCH_ARGS="--device cpu"              # no GPU
make reproduce BENCH_ARGS="--only credit-g,abalone"   # a subset of datasets
```

Full per-dataset detail lands in `tabicl_repro/results/`. **`make eval`** prints
the top-5 rows for the same query with and without the TabICL within-table
channel so you can see the ablation live.

---

## What's in the box

- **Tabular RAG** over a realistic trading-floor corpus (trades, swap/bond term
  sheets, positions & P&L, counterparty/ISDA registers, instrument static) plus a
  small license-clean **real** sample from SEC EDGAR. 24 files, 36 tables, **7,492
  rows**.
- **A grounded chatbot** (`make chat`) that answers natural-language questions
  over any folder of spreadsheets, citing the exact source rows.
- **TabICLv2** (the in-context tabular foundation model) used two ways: (1) a
  reproduction of its headline benchmark claim, and (2) a from-scratch *method
  demo* we train and serve ourselves.
- **A project-manager + domain-expert framework** (`.claude/`, `experts/`): each
  subsystem (finance data, TabICL, tabular RAG, MLOps/serving) has a dated,
  sourced knowledge base that the work was built against.

---

## Architecture

```
                          free-text query
                                │
        ┌───────────────────────▼────────────────────────┐
        │ query parser (rag/query/parser.py)              │
        │  • regex/heuristics: currency, notional         │
        │    threshold, maturity year, instrument kind    │  ← precision-critical,
        │  • local Ollama llama3.2:3b (structured JSON)   │     authoritative
        │  → {structured filters, semantic_string}        │
        └───────────────────────┬────────────────────────┘
                                 │
   ┌─────────────────────────────▼─────────────────────────────┐
   │ retrieval pipeline (rag/retrieval/pipeline.py)             │
   │                                                            │
   │  soft structured prefilter  (.where, progressively relaxed)│
   │            │                                               │
   │   ┌────────▼────────┐   ┌──────────────────┐               │
   │   │ dense (bge-m3)  │   │ lexical FTS (BM25)│  ← 2 core     │
   │   └────────┬────────┘   └─────────┬────────┘     channels  │
   │            └────────RRF fuse──────┘                        │
   │                     │        ┌──────────────────────────┐  │
   │                     │        │ TabICL within-table      │  │
   │                     ├────────┤ nearest-neighbour expand │  │ ← ablatable
   │                     │  RRF   │ (manual RRF fuse)        │  │   add-on
   │                     │        └──────────────────────────┘  │
   │           ┌─────────▼──────────┐                           │
   │           │ cross-encoder rerank (bge-reranker-v2-m3)      │
   │           └─────────┬──────────┘                           │
   │            top-k rows + provenance + score breakdown       │
   └─────────────────────┬─────────────────────────────────────┘
                          │
         FastAPI (serve/model_server.py)  →  web/index.html  (search UI)
                          │                  rag/chat_cli.py  (grounded chatbot)
```

- **Store:** [LanceDB](https://lancedb.com) — embedded, no server process. One
  table holds the dense vector, FTS text, typed scalar columns (for `.where`
  filters), provenance, and an optional `tabicl_vector` per row.
- **Embedder:** `BAAI/bge-m3` (1024-d). **Reranker:** `BAAI/bge-reranker-v2-m3`.
  **Query LLM:** `llama3.2:3b`. **Chat LLM:** `llama3:latest`. Both via Ollama.
- **Ablation:** `use_tabicl=False` (the default) gives the exact 2-channel hybrid
  + rerank; turning it on fuses the TabICL within-table neighbour channel.

---

## Granular targets

Every procedure above decomposes into idempotent, individually-runnable steps
(each guarded by a stamp under `.make/`, so re-running only redoes changed work):

| Target | What it does |
|---|---|
| `make setup` | verify/create the conda env + core deps |
| `make warmup` | **only networked step** — download HF models into `./.hfcache` + `ollama pull llama3.2:3b` |
| `make data` | generate the synthetic corpus + fetch the real EDGAR sample (skips if present) |
| `make datasets` | `make data` **plus** pre-fetch the OpenML benchmark sets (everything, for offline use) |
| `make index` | build the LanceDB hybrid index (skips if already built) |
| `make serve` | launch FastAPI + the web search UI on `127.0.0.1:8000` |
| `make chat` | grounded chatbot REPL; `make chat DATA=/my/folder` chats over **your** spreadsheets |
| `make train` | train the small from-scratch TabICLv2 method-demo model |
| `make reproduce` | run the TabICLv2 benchmark subset |
| `make eval` | RAG mini-ablation: the swap query with / without the TabICL channel |
| `make lock` | refresh `requirements.lock.txt` from the live env (env-parity) |
| `make clean` / `make distclean` | drop stamps / also drop the index + HF cache |

Common override knobs: `make serve PORT=8001`, `make train TRAIN_ARGS="--smoke"`,
`make chat DATA=/my/folder CHAT_ARGS="--tabicl"`, `make reproduce BENCH_ARGS="--device cpu"`.
Run `make help` for the full list.

---

## API (served at `127.0.0.1:8000` by `make serve`)

- `GET  /` — the search page.
- `POST /search` — `{query, k?, use_tabicl?, use_reranker?, use_llm?}` →
  `{results:[{fields, provenance:{file,sheet,row}, scores:{hybrid_rrf,tabicl_sim,fused_rrf,cross}}], parsed_filters, semantic_string}`.
- `POST /retrieve` — RAG-fetch: the same rows as `/search`, each tagged with a
  1-based `context_id` plus a numbered `context_block` for grounding (no LLM).
- `POST /chat` — grounded structured answer over retrieved rows:
  `{question, history?, k?, model?, use_tabicl?, use_reranker?, use_llm?}` →
  `{answer:{answer_type, answer_text, value_*}, citations:[{context_id, file, sheet, row}], llm_available}`.
  Always HTTP 200: if the LLM is down it returns `insufficient_context=true`,
  `llm_available=false` (never 500). This is the engine the `make chat` CLI uses.
- `POST /predict` — TabICL in-context demo: a named dataset (`iris`/`wine`/
  `breast_cancer`) or a tiny `{X_train,y_train,X_test}` → predictions (+ accuracy).
- `GET  /health` — `{status, index_rows, tabicl_checkpoint_in_use, tabicl_source,
  models_loaded, device, chat_model, ollama}`.

---

## Offline operation

The single networked step is `make warmup` (or `make datasets` to also pre-fetch
the benchmark data). It:

1. populates a **project-local** HF cache (`HF_HOME=./.hfcache`) with `bge-m3` and
   `bge-reranker-v2-m3` (hardlinking from an existing local cache when possible,
   so it's instant and uses ~no extra disk), and
2. `ollama pull llama3.2:3b` into the local Ollama store. (For the chatbot, also
   `ollama pull llama3:latest`, or reuse the parser model via `CHAT_MODEL=llama3.2:3b`.)

Thereafter `make index` / `make serve` / `make chat` run with `HF_HUB_OFFLINE=1`
`TRANSFORMERS_OFFLINE=1`, so the box can be airgapped. LanceDB is embedded (no DB
service) and Ollama is a local daemon, so there are no remote dependencies at
serve time. If Ollama is down, query parsing gracefully degrades to the regex
pass and the chatbot reports insufficient context.

For an air-gapped rebuild of the whole env, `make lock` freezes the exact pip
lockfile; the `Makefile` header documents how to vendor a wheelhouse + caches into
an offline bundle.

---

## Results

### TabICLv2 benchmark reproduction (directional, 8 OpenML datasets)

Released v2 weights, **no per-dataset tuning**, vs. tuned-default sklearn
baselines; ranked by a single primary metric per dataset, ranks averaged
(lower = better). Full detail in `tabicl_repro/results/results.md`.

| model | average rank | rank-1 wins |
|---|---|---|
| **TabICLv2** | **1.125** | **7 / 8** |
| RandomForest | 2.250 | 1 / 8 |
| HistGradBoost | 2.625 | 0 / 8 |

Confirms the direction of the paper's headline claim on a small, defensible
subset (≈48 s on one RTX 4090). Not the full TabArena/TALENT benchmark.

### RAG retrieval

The corpus is built so that answerable queries (e.g. "USD interest-rate swaps
maturing in 2027 with notional over 50M") have guaranteed-present matching rows.
The regex pass extracts the precision-critical constraints (currency, numeric
threshold, maturity year, instrument kind) as hard-but-soft filters; the hybrid +
cross-encoder stack ranks the semantic matches. Run `make eval` to see the
two-channel baseline vs. the TabICL-augmented ranking on the swap query.

> The from-scratch model (`make train`) is an explicitly scaled-down **method
> demo** and is much weaker than the released weights; `/predict` uses
> `checkpoint="auto"` (latest local checkpoint if present, else released weights).

---

## Directory map

```
TabCL/
├── Makefile                 # the one-`make` entry point (this product)
├── README.md                # you are here
├── environment.yml          # the `tabcl` conda env
├── serve/
│   ├── model_server.py      # FastAPI app: / /search /retrieve /chat /predict /health
│   ├── tabicl_predict.py    # sklearn-style TabICLPredictor (checkpoint="auto")
│   └── warmup.py            # one-time HF model warm-up into $HF_HOME
├── web/
│   └── index.html           # the search webpage (no build step)
├── rag/
│   ├── ingest/              # spreadsheet discovery + normalization
│   ├── ontology.py          # canonical fields + typed scalar columns
│   ├── embed/               # bge-m3 serializer/embedder + TabICL adapter
│   ├── query/parser.py      # free-text → {filters, semantic_string}
│   ├── retrieval/pipeline.py# hybrid search + TabICL channel + rerank  → search()
│   ├── chat/                # grounded-chat engine (retrieve + structured generate)
│   ├── chat_cli.py          # the `make chat` terminal REPL over any index
│   ├── build_index.py       # build the LanceDB index
│   ├── search_cli.py        # CLI search (used by `make eval`)
│   └── index/               # built indexes (tabcl_lancedb + per-folder chat_* indexes)
├── scripts/
│   ├── gen_synthetic_corpus.py  # deterministic synthetic trading-floor corpus
│   └── fetch_real_sample.py     # small license-clean SEC EDGAR sample
├── data/                    # synthetic/ + real_sample/ (+ MANIFEST.md)
├── tabicl_repro/            # benchmark reproduction (run_benchmark.py + results/)
├── tabicl_train/            # train_small.py + checkpoints/ + config.md (train-from-scratch)
├── eval/                    # RAG eval & ablation
├── experts/                 # domain-expert knowledge bases (finance, tabicl, rag, mlops)
└── .claude/                 # project-manager skill + expert agent definitions
```

---

## License / data provenance

Synthetic data is generated locally and deterministic (`--seed 42`); all
ISIN/CUSIP/LEI/FIGI carry real check digits. The real sample is from the SEC
EDGAR Financial Statement Data Sets (U.S. Government work, public domain). See
`data/MANIFEST.md` and `data/real_sample/README.md`.
