---
title: "TabCL — A Fully-Local Tabular Foundation-Model RAG: Implementation Report"
author: "TabCL Project"
date: "June 2026"
---

# Introduction

TabCL is a fully local, offline-capable system that lets a user **free-text search a corpus
of messy financial/legal spreadsheets** and get back ranked rows with full provenance
(file / sheet / row) and a per-channel score breakdown. It is built around **TabICLv2**
(arXiv:2602.11139, SODA/Inria), an in-context tabular foundation model, used two ways:
(i) we reproduce its headline benchmark claim with the *released* weights, and (ii) we train
our own scaled-down TabICLv2-family models from scratch on synthetic data and serve them as a
method demo. On top of TabICLv2 we build a **hybrid retrieval pipeline** — structured
pre-filters parsed from the query, a dense text-embedding channel, a lexical (BM25) channel,
an optional TabICL row-embedding channel, reciprocal-rank-fusion, and a cross-encoder
reranker — over a **7,492-row** trading-floor corpus (deterministic synthetic workbooks plus a
license-clean SEC EDGAR sample).

This report documents the **implementation**. Section 2 details the TabICLv2
**neural-network architecture**. Sections 3–4 explain **how tables are represented** — both
the in-context tabular encoding fed to the model and the row-embedding extracted for
retrieval — and the **data-symmetry handling** (row-permutation invariance, column-permutation
equivariance, and the positional-encoding choices) that underpins it. Section 5 covers how we
train the small models; Section 6 reports results (benchmark reproduction, zero-shot accuracy
spread on real data, model-size scaling with statistical significance, and the retrieval
ablation); Section 7 describes the hybrid RAG system; and Section 8 gives the honest
limitations of a method demo at a fraction of SOTA scale.

## System stack (for orientation)

Everything runs on one host and is offline after a one-time model warm-up. The text embedder is
`BAAI/bge-m3` (1024-d); the reranker is `BAAI/bge-reranker-v2-m3`; query parsing uses a local
`llama3.2:3b` via Ollama (with a deterministic regex fallback); the vector store is embedded
**LanceDB** (dense vector + native full-text + typed scalar columns + an optional per-row TabICL
vector). Serving is a **FastAPI** app exposing `/search`, `/predict`, and (Phase 2) `/retrieve`
and `/chat`; experiment tracking is **MLflow** on a separate 24 GB compute host. Training, the
size sweep, and the real-data benchmark all run on that compute host; the laptop drives
orchestration and serves the demo.
