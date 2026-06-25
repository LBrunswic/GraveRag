# Intent

> This file captures the user's intent for the TabCL project. It is the source of truth for *what the
> user wants*. Treat it as immutable; if reality forces a change, surface it to the user rather than
> silently drifting.

## The objective (in the user's words, lightly normalized)

Build a **SOTA RAG system for tabular data** containing **text, dates and numbers**.

1. **Start from the paper** [arXiv 2602.11139](https://arxiv.org/abs/2602.11139) — *TabICLv2: A better,
   faster, scalable, and open tabular foundation model* (SODA/Inria) — which broke several benchmarks
   using **synthetic data**. Find a GitHub repository reproducing their experiments (the authors' repo
   [soda-inria/tabicl](https://github.com/soda-inria/tabicl) is the starting point), set up a new
   environment, and **run the experiments to reproduce their results**.
2. Then **set up a RAG based on the embeddings they propose**, on a **spreadsheet dataset found online**
   (a diverse, big-enough one).
3. Finally, build a **full end-to-end product**: a folder of spreadsheets is provided; the `make` command
   sets up the full RAG and a **simple webpage on localhost** hosting **search across the spreadsheets
   from free-text user input**. For the demo, the dataset should be **as close as possible to
   financial/legal data of the kind found on a trading floor**.

## How to build it (the meta-system the user specified)

- Define a **`project-manager` skill** with an **`intent.md`** (this file) and a **`plan.md`** detailing
  the steps toward the proof of concept and the product.
- The PM is assisted by a class of agents called **experts**, each with a **knowledge base** (a folder
  with a `knowledge.md` file and a subfolder of entries). **Each entry is the result of an online search**
  to ground the expert with up-to-date research articles, best practices, etc.
- The PM has actions:
  - **review-improve the plan** based on the current state of the project (`review-plan`).
  - **`manage-expert`** with options **`new <expert-name> <scope>`** and
    **`seek_knowledge <expert-name> <topic>`**.
  - **`review-expertise`** (added 2026-06-23) — dispatches experts to review the intent/plan/codebase and
    assess **expertise coverage**: is every aspect of the project owned by some expert, is the owner
    knowledgeable, and does its knowledge base need enhancing to lift uncertainties? It then proposes new
    experts and runs `seek_knowledge` to close the gaps.
  - **`sprint`** — decides the next batch of work to execute and dispatches experts to conduct it.

## Decisions locked with the user (2026-06-22)

| Topic | Decision |
|---|---|
| TabICL target | Train our **own small TabICLv2-family model from scratch** on synthetic data **and serve it**, **and** reproduce the published benchmark numbers with the **released weights**. (Full SOTA-matching pretraining is infeasible on the available 16 GB GPU and v2 pretraining code is unreleased.) |
| TabICL in the RAG | **Hybrid** retrieval: structured filters + local text embeddings as the core; the **TabICLv2 row-embedding channel is an ablatable, A/B-measured add-on** (no public embedding API; extracted via a CLS-token forward hook; not comparable across sheets; unproven retrieval value). |
| Demo data | **Both**: a synthetic trading-floor corpus (primary) + a small real public sample. |
| Deployment | **Fully local/offline**: local text embedder, local LLM (Ollama) for query parsing, on-host TabICLv2 weights, embedded vector store (LanceDB). No data leaves the machine. |

## Decisions locked with the user (2026-06-23)

| Topic | Decision |
|---|---|
| Compute host | **`node1`** (RTX 4090 **24 GB**, reachable by passwordless `ssh node1`, conda env `tabcl`, repo at `~/TabCL`) is the **heavy-compute host** — the laptop overheats under sustained GPU load. Training, the size sweep, and benchmark eval run there; the laptop drives orchestration and serves the demo. |
| Experiment tracking | Stand up **MLflow on `node1`** as the single experiment-tracking system. Training runs, the model-size sweep, the real-test benchmark, and the RAG eval all log params/metrics/artifacts there; the tracking UI is reachable from the laptop. |
| Benchmark | Add a **scaling & generalization benchmark**: (a) study the **effect of model size on accuracy** (train a sweep of model sizes — plus released weights as the anchor — and plot accuracy vs. params); (b) on a **non-artificial (real) dataset used for *test only*, never train/finetune**, evaluate **zero-shot / in-context** and report the **accuracy *spread* across the target distribution** (variation across datasets with different class balances / #classes, and per-class), with **no per-dataset retraining or finetuning**. |
| Serving host (amended 2026-06-23) | The **RAG API + chatbot serving** also move to **`node1`** — the laptop overheats under serving GPU load too (bge-m3 + reranker + TabICL + the Ollama chat LLM co-resident). The laptop now runs only a **browser + an SSH tunnel**; `make serve-node1` brings the FastAPI app + Ollama up on node1 (localhost-bound), reached via an SSH ControlMaster tunnel — **mirroring MLflow-on-node1**. Local `make serve` is retained. Still fully local/offline, no LAN exposure. This supersedes the earlier "the laptop serves the demo" split. |

## Hardware budget
- **Laptop (orchestration + browser/tunnel):** RTX 4090 Laptop GPU 16 GB · 32 cores · 45 GB RAM · 2.7 TB free · Python 3.12 (miniconda) · conda · make · docker. *(Demo serving moved to `node1` 2026-06-23 — overheats under GPU load.)*
- **`node1` (heavy compute + MLflow tracking + demo serving, added 2026-06-23):** RTX 4090 **24 GB** · conda env `tabcl` · repo at `~/TabCL` · passwordless `ssh node1`.

## Phase 2 — new objectives (2026-06-23)

After the proof-of-concept + product (Phase 1, S0–S11) the user opened a second phase. These extend the
intent; they do not replace it.

1. **A detailed LaTeX implementation report** documenting the system's implementation: the **neural-net
   architecture**, **how tables are represented**, and **data-symmetry handling** (permutation
   invariance/equivariance). Compiled to PDF, fully local.
2. **A RAG-fetch API + an LLM-powered chatbot API** on top of the existing RAG, so an LLM chatbot can be
   built over the corpus — both delivered **as APIs** (a `/retrieve` building block and a grounded
   `/chat` that answers with cited sources).
3. **An agentic QA test dataset with a programmatic reward.** Agents review the corpus and find **precise
   queries answerable by specific documents**; each item is a question + a verifiable answer (number,
   date, list of transactions, table of values) + the corresponding **source documents**. The reward
   scores **programmatically** whether the chatbot found the right answer **and** cited the right sources.

### Decisions locked with the user (2026-06-23, Phase 2)

| Topic | Decision |
|---|---|
| Report timing/scope | **Two passes** — the **core-system** report first; **extend** it with chatbot + QA sections after those land. |
| Report style | **Engineering technical report** — single-column, narrative + math, ~12–18 pp, technical but self-contained. |
| Chatbot default LLM | **`llama3:8b`** (`TABCL_CHAT_MODEL`), `llama3.2:3b` as a per-request override. Manage 16 GB VRAM co-residency; heavy QA scoring on `node1`. |
| QA answer types | **Extraction + lists/tables** — values copied **verbatim** from retrieved rows (number/date/list/table/bool). **No** server-side aggregates this phase. |
| Locality | Unchanged: **fully local/offline**, **no training on the laptop**. |

## Phase 3 — new objectives (2026-06-25)

After the dataset-expansion + agentic QA-mining work (5 new openly-licensed real families + 485
corpus-verified mined QA items), the user opened a third extension. These extend the intent; they do not
replace it.

1. **Extend the query-answer datasets** leveraging the new datasets — grow each mined per-dataset QA set
   with more items (the same corpus-verified mining method).
2. **Extend the models benchmarked against the QA datasets** — benchmark **both** a panel of local chat
   answerer LLMs and our own trained TabICL-family models against the QA datasets.
3. **A long training of differently-sized models, benchmarking QA accuracy across model size and training
   checkpoints** — train a size sweep with periodic checkpoints and measure QA accuracy as a function of
   model size and checkpoint.

### Decisions locked with the user (2026-06-25, Phase 3)

| Topic | Decision |
|---|---|
| Which models | **Both** axes — (a) a chat-LLM answerer panel (local Ollama models compared on the QA datasets) **and** (b) a trained TabICL-family **size × checkpoint** study. The two axes are orthogonal. |
| QA dataset extension | **More items, same style** — scale up the existing single-row-lookup + free-text mining; no new question modalities this pass. |
| Compute / locality | Unchanged: the long training + benchmarking run on **node1**; **fully local/offline**, no training on the laptop. |

## Phase 3 addendum — TabICL architecture research: Hyper-Connections (2026-06-25)

The user added a TabICL foundation-model **architecture-research** objective (spec:
`~/.claude/plans/i-want-to-envision-silly-kay.md`): raise representational capacity **per FLOP** by
replacing TabICL's single residual stream with **n parallel orthogonal-mixed streams** (Hyper-Connections,
JPmHC / arXiv 2602.18308), screened before training by the local `resnet-spectrum` dynamical-isometry
library. This extends the intent (a better TabICL model); it does not replace it.

### Decisions locked with the user (2026-06-25, Phase 3 addendum)

| Topic | Decision |
|---|---|
| Objective | A **better model at fixed compute** — headline = **quality-per-FLOP** vs the from-scratch baseline on the OpenML-CC18 repro suite; an orthogonal-vs-bistochastic mixer contrast is the dynamical-isometry mechanism check. |
| Scale | **Tiny model first**; scale up (deeper/wider) **only if** the CPU pre-screen + tiny ablation warrant it. |
| Readout / scope | Keep the **row-embedding width unchanged** (HC collapses its streams before the CLS readout) → **zero downstream / RAG / LanceDB change**; clean `hc_enabled` off/on A/B. **From-scratch only** (`tabicl_train/`; the released checkpoint cannot be retrofitted). |
