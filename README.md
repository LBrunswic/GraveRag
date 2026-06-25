# TabCL — hybrid tabular RAG over a spreadsheet corpus, served with one `make`

TabCL is a fully-local, offline-capable system that lets you **free-text search a
corpus of messy financial/legal spreadsheets** and get back ranked rows with full
provenance (file / sheet / row) and a per-channel score breakdown. It pairs a
**hybrid retrieval pipeline** (dense + lexical + cross-encoder rerank) with an
**ablatable TabICLv2 channel** that exploits *within-table* structure, plus a
local LLM that turns a query into precise structured filters.

```
make            # sets everything up and serves a search webpage at
                # http://127.0.0.1:8000  — that's the whole demo
```

After a one-time online **warm-up** (model downloads), every later run works with
the network down.

---

## What's in the box

- **Tabular RAG** over a realistic trading-floor corpus (trades, swap/bond term
  sheets, positions & P&L, counterparty/ISDA registers, instrument static) plus a
  small license-clean **real** sample from SEC EDGAR. 24 files, 36 tables, **7,492
  rows**.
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
                FastAPI (serve/model_server.py)  →  web/index.html
```

- **Store:** [LanceDB](https://lancedb.com) — embedded, no server process. One
  table holds the dense vector, FTS text, typed scalar columns (for `.where`
  filters), provenance, and an optional `tabicl_vector` per row.
- **Embedder:** `BAAI/bge-m3` (1024-d). **Reranker:** `BAAI/bge-reranker-v2-m3`.
  **Query LLM:** `llama3.2:3b` via the local Ollama daemon.
- **Ablation:** `use_tabicl=False` (the default) gives the exact 2-channel hybrid
  + rerank; turning it on fuses the TabICL within-table neighbour channel. The UI
  has a toggle.

---

## How to run

Prerequisites: a `tabcl` conda env (auto-created from `environment.yml` if
missing), and the local **Ollama** daemon running (`ollama serve`). The first run
needs network for the warm-up; everything after is offline.

```bash
make            # setup → warmup → data → index → serve
```

Then open **http://127.0.0.1:8000** and search, e.g.:

> `USD interest-rate swaps maturing in 2027 with notional over 50M`

The page shows the parsed filters, the semantic string, and each result's key
fields + provenance + per-channel scores. A "use TabICL channel" toggle and a `k`
selector let you ablate live.

### Granular targets

| Target | What it does |
|---|---|
| `make setup` | verify/create the conda env + core deps |
| `make warmup` | **only networked step** — download HF models into `./.hfcache` + `ollama pull llama3.2:3b` |
| `make data` | generate the synthetic corpus + fetch the real EDGAR sample (skips if present) |
| `make index` | build the LanceDB hybrid index (skips if already built) |
| `make serve` | launch FastAPI + the web UI on `127.0.0.1:8000` |
| `make reproduce` | run the TabICLv2 benchmark subset |
| `make train` | train the small from-scratch TabICLv2 method-demo model |
| `make eval` | RAG mini-ablation: the swap query with / without the TabICL channel |
| `make serve-node1` | **recommended low-heat path** — serve from node1 over an SSH tunnel (see below) |
| `make clean` / `make distclean` | drop stamps / also drop the index + HF cache |

Override knobs: `make serve PORT=8001`, `make train TRAIN_ARGS="--max_steps 8000"`.

### Low-heat serving on node1 (recommended)

The full serve stack — `bge-m3` + `bge-reranker-v2-m3` + TabICL + the Ollama chat
LLM — is heavy enough that running it all on a 16 GB **laptop** GPU overheats it.
The fix mirrors `make mlflow` exactly: run the FastAPI server on **node1** (the
RTX 4090 24 GB desktop), bound to localhost, and reach it from the laptop over an
**SSH tunnel**. The laptop is just a browser + tunnel; node1's server talks to
node1's own Ollama on localhost (no second tunnel), so nothing changes for the UI.

```bash
make serve-node1-provision   # ONE-TIME [network on node1]: rsync code+data -> node1,
                             #   download HF weights, pull llama3:latest + llama3.2:3b,
                             #   build the LanceDB index over data/.
make serve-node1             # start the server on node1 (idempotent) + open the tunnel
# → browse http://127.0.0.1:8000   (same page, same /search /chat /predict)
make serve-node1-status      # tunnel state + node1 /health (index_rows, device, chat_model)
make serve-node1-stop        # close the tunnel + stop the node1 server (port-scoped, safe)
```

After provisioning, `make serve-node1` is fully offline (node1 serves under
`HF_HUB_OFFLINE=1`; localhost binding + SSH tunnel only, no LAN exposure). The
two tunnels (MLflow :5000, serve :8000) coexist. Knobs: `NODE1`, `SERVE_PORT`,
`CHAT_MODEL` (default `llama3:latest`). Driver: `mlops/serve_ctl.sh`.

### API (served at `127.0.0.1:8000`)

- `GET  /` — the search page.
- `POST /search` — `{query, k?, use_tabicl?, use_reranker?, use_llm?}` →
  `{results:[{fields, provenance:{file,sheet,row}, scores:{hybrid_rrf,tabicl_sim,fused_rrf,cross}}], parsed_filters, semantic_string}`.
- `POST /predict` — TabICL in-context demo: a named dataset (`iris`/`wine`/
  `breast_cancer`) or a tiny `{X_train,y_train,X_test}` → predictions (+ accuracy).
- `GET  /health` — `{status, index_rows, tabicl_checkpoint_in_use, models_loaded, device}`.

---

## Offline operation

The single networked step is `make warmup`. It:

1. populates a **project-local** HF cache (`HF_HOME=./.hfcache`) with `bge-m3` and
   `bge-reranker-v2-m3` (hardlinking from an existing local cache when possible,
   so it's instant and uses ~no extra disk), and
2. `ollama pull llama3.2:3b` into the local Ollama store.

Thereafter `make index` / `make serve` run with `HF_HUB_OFFLINE=1`
`TRANSFORMERS_OFFLINE=1`, so the box can be airgapped. LanceDB is embedded (no DB
service) and Ollama is a local daemon, so there are no remote dependencies at
serve time. If Ollama is down, query parsing gracefully degrades to the regex
pass.

> **Memory note (16 GB GPU):** the server probes free VRAM at startup and falls
> back to CPU for the RAG models when little is free (e.g. a training job is
> running), so the demo always works. Override with `TABCL_DEVICE=cuda|cpu`.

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
│   ├── model_server.py      # FastAPI app: / /search /predict /health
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
│   ├── build_index.py       # build the LanceDB index
│   ├── search_cli.py        # CLI search (used by `make eval`)
│   └── index/tabcl_lancedb/ # the built index (vector + FTS + scalars)
├── scripts/
│   ├── gen_synthetic_corpus.py  # deterministic synthetic trading-floor corpus
│   └── fetch_real_sample.py     # small license-clean SEC EDGAR sample
├── data/                    # synthetic/ + real_sample/ (+ MANIFEST.md)
├── tabicl_repro/            # benchmark reproduction (run_benchmark.py + results/)
├── tabicl_train/            # train_small.py + checkpoints/
├── eval/                    # RAG eval & ablation (Sprint 5)
├── experts/                 # domain-expert knowledge bases (finance, tabicl, rag, mlops)
└── .claude/                 # project-manager skill + expert agent definitions
```

---

## License / data provenance

Synthetic data is generated locally and deterministic (`--seed 42`); all
ISIN/CUSIP/LEI/FIGI carry real check digits. The real sample is from the SEC
EDGAR Financial Statement Data Sets (U.S. Government work, public domain). See
`data/MANIFEST.md` and `data/real_sample/README.md`.
