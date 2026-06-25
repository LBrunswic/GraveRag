---
topic: LanceDB ANN index choice at our scale (~7.5k rows; flat/brute-force vs IVF_PQ vs IVF_HNSW) and how it changes at scale; cross-encoder rerank latency reduction (fp16, candidate_k, batching)
expert: tabular-rag-expert
date: 2026-06-23
sources:
  - https://docs.lancedb.com/indexing/vector-index
  - https://www.lancedb.com/documentation/concepts/indexing.html
  - https://lancedb.github.io/lancedb/js/interfaces/IvfPqOptions/
  - https://thedataquarry.com/blog/vector-db-3/
  - https://huggingface.co/BAAI/bge-reranker-v2-m3
  - https://bge-model.com/bge/bge_reranker_v2.html
  - https://github.com/FlagOpen/FlagEmbedding/issues/1088  # reranker throughput benchmark
  - https://www.spheron.network/blog/self-host-embedding-reranker-tei-gpu-cloud/  # fp16 throughput
  - rag/build_index.py + rag/retrieval/pipeline.py + rag/index/.../build_stats.json (this repo)
confidence: medium-high   # LanceDB index taxonomy verified vs docs; the "flat wins at 7.5k rows" recommendation follows directly but the exact recall delta on our index is unmeasured (the A/B is the deferred S5 task)
---

# LanceDB ANN at 7.5k rows + rerank latency reduction

## Key takeaways
- **At our scale (~7,486 rows, 1024-d bge-m3) the ANN index should be FLAT / brute-force, not IVF_PQ.**
  PQ is a **lossy** quantization that trades recall for speed/memory; at a few thousand rows the speed it
  buys is irrelevant (an exact scan of 7.5k × 1024 floats is sub-10 ms on the 4090) while the recall loss
  is pure downside. S4 shipped `IVF_PQ(cosine)` and still saw P@10 = 10/10 on the canonical query **only
  because** below the training threshold PQ degenerates toward flat behaviour and the structured filters
  shrink the candidate set first — but the principled choice here is exact search.
- **LanceDB index taxonomy (current docs):** IVF family = `IVF_FLAT`, `IVF_PQ`, `IVF_RQ`, `IVF_SQ`, plus
  IVF+HNSW hybrids `IVF_HNSW_FLAT`, `IVF_HNSW_PQ`, `IVF_HNSW_SQ`. **HNSW is NOT a top-level index** in
  LanceDB — it only exists as a *sub-index inside IVF partitions* (vectors are partitioned by IVF, then
  each probed partition is searched with an HNSW graph). So "HNSW vs IVF_PQ" is a false dichotomy here;
  the real axes are **(a) partitioning** (none=flat / IVF) and **(b) quantization** (none=FLAT / PQ / SQ / RQ).
- **Brute-force is `num_partitions == num_rows` (IVF-FLAT limit): recall 1.0.** LanceDB OSS does not
  auto-build an index (you call `create_index`); for small datasets the docs explicitly say brute-force
  **without an index** can be more efficient than the overhead of training IVF. **At 7.5k rows: skip the
  ANN index (or use `IVF_FLAT`)** and let it scan exactly. PQ/HNSW only earn their keep at ~100k–1M+ rows.
- **Default partitioning (when you DO index):** `num_partitions ≈ sqrt(num_rows)` (concepts doc) — for
  7.5k that's ~86 partitions, i.e. ~87 rows each, which makes IVF nearly pointless at this size. PQ
  starting point `num_sub_vectors ≈ dim // 8` (128 sub-vectors for 1024-d). `nprobes` is auto-tuned;
  raise only if recall is low. `refine_factor` re-ranks the PQ candidates against full-precision vectors
  to recover quantization loss — **if you keep PQ, set `refine_factor` (e.g. 10) to claw back recall.**
- **Scaling rule of thumb** (Data Quarry / LanceDB docs): under ~10–50k rows → flat; tens of thousands to
  low millions → IVF_PQ (+ refine_factor) or `IVF_HNSW_SQ` ("best recall/latency trade-off" per docs);
  very large / high-dim with memory pressure → `IVF_RQ` ("best compression"). Re-evaluate the index choice
  **only when the corpus grows by ~1–2 orders of magnitude**, not before.
- **Rerank latency levers (in priority order):** (1) **fp16** the cross-encoder (`use_fp16=True`/
  `--dtype float16`; Ampere/Hopper get max throughput, negligible quality loss); (2) **shrink
  `candidate_k`** — rerank cost is ~linear in pairs (S4: 1.3 s @5 → 6.9 s @50, fp32, contended GPU);
  (3) **one batched `predict`** over all pairs (already done in `pipeline.py` — never loop per-pair);
  (4) keep rerank input to the serialized `text` column (8192 ctx is plenty; shorter = faster).

## Details

### 1. Why flat at 7.5k rows (the deferred S4/S5 A/B, with the expected answer)
A full cosine scan of 7,486 × 1024 fp32 vectors is ~7.7M dot-product dims/query → microseconds–low-ms on
a 4090; the retrieval core is already 20–100 ms dominated by FTS + Python glue, not the vector scan. PQ
compresses each vector to a few bytes and approximates distance — useful when you can't scan everything,
useless when you can. **Recommended A/B (node1):** rebuild the index three ways — (a) no vector index
(brute force), (b) `IVF_PQ` as shipped, (c) `IVF_PQ` + `refine_factor=10` — and run `eval/run_eval.py`
`ii_dense`/`iii_hybrid`. Expectation: (a) ≥ (c) ≥ (b) on recall@k, with (a)'s latency indistinguishable
at this size. Lock (a) flat as the default; document that PQ is a scale-up option. Note S4 already flagged
"`IVF_PQ` needs ≥256 rows to train (skips gracefully below that → flat)" — so the 358-row term_sheet and
62-row counterparty families were effectively flat anyway; only the big families (blotter 2340, edgar
2426) actually got quantized.

### 2. Index-choice cheat-sheet for this project
| Corpus size | Recommended | Why |
|---|---|---|
| **≤ ~10k (us, 7.5k)** | **no index / `IVF_FLAT`** | exact, recall 1.0, scan is sub-10 ms; PQ buys nothing |
| ~10k–1M | `IVF_PQ` + `refine_factor`, or `IVF_HNSW_SQ` | partitioning + light quantization; HNSW-SQ best recall/latency |
| > 1M / memory-bound | `IVF_RQ` / `IVF_HNSW_PQ` | aggressive compression |

Keep the **native FTS** (`use_tantivy=False`) and the 11 scalar indexes regardless of scale — those drive
the precision-critical pre-filters and are cheap. `tbl.optimize()` after writes to fold new rows in.

### 3. Rerank latency reduction (concrete)
- **fp16:** `CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")` then run in half precision (HF TEI
  uses `--dtype float16`; sentence-transformers CrossEncoder honours autocast/`.half()`). ~2× throughput
  on Ampere/Hopper, quality delta negligible for reranking. The model is ~568M params (XLM-RoBERTa-large),
  so fp16 ≈ ~1.1 GB weights — trivial on the 4090.
- **candidate_k:** the single biggest knob. The pipeline reranks `fused_order[:candidate_k]`; dropping
  50→25 roughly halves rerank wall-time. Because S5 shows structured filters already prune hard, a small
  `candidate_k` (20–30) likely loses no precision — measure on node1 (the candidate_k sweep in the
  companion rerank-A/B entry).
- **batching:** `reranker().predict(pairs, convert_to_numpy=True)` over the *whole* candidate list in one
  call is already implemented — this is the right pattern (per-pair calls would be ~`candidate_k`× slower).
- **don't pay for what you don't need:** the cross-encoder is the costliest stage with the LLM off
  (S4: ~1.3–6.9 s vs ~0.1 s retrieval). For a low-latency demo mode, expose rerank-off + small candidate_k;
  for max precision, rerank-on fp16 with the tuned candidate_k.

### 4. Throughput context (secondary sources, GPU)
Reported reranking on a single GPU is "under ~50 ms" for modest batches; a TEI fp16 deployment of
bge-reranker-v2-m3 sustains low-single-digit→tens of docs per call at 512-token chunks. These are
order-of-magnitude guides — **the authoritative numbers are the S4 measurements on our own 4090** (warm,
batched): 1.3 s @5 → 6.9 s @50 cands fp32 on a *contended* GPU. Re-benchmark fp16 + uncontended on node1.

## Open questions
- **Exact recall delta of flat vs IVF_PQ vs IVF_PQ+refine on our 7.5k index** — predicted ≈0 quality cost
  for flat with a latency win; run the 3-way rebuild + `run_eval` on node1 and lock the default.
- **fp16 rerank speedup on the 4090 (uncontended)** vs the S4 fp32 contended numbers — measure ms @
  candidate_k ∈ {20,50,100}; find the precision/latency knee.
- **When (corpus size) does flat stop being best here?** Rough threshold ~50k–100k rows for 1024-d; pin it
  empirically before any production scale-up, and pre-wire the `IVF_HNSW_SQ` / `IVF_PQ+refine` swap.
- **Does LanceDB 0.33 expose a clean way to force brute-force per-query** (e.g. not creating the vector
  index at all, or `nprobes`→all)? Verify the exact OSS API to *guarantee* exact search at build time.

## Sources
- LanceDB Vector Index docs (IVF/PQ/RQ/SQ/HNSW variants, HNSW as IVF sub-index, params) — https://docs.lancedb.com/indexing/vector-index
- LanceDB indexing concepts (num_partitions ≈ sqrt(num_rows), IVF-PQ & HNSW guide) — https://www.lancedb.com/documentation/concepts/indexing.html
- LanceDB IvfPqOptions (num_sub_vectors ≈ dim//8, nprobes, refine) — https://lancedb.github.io/lancedb/js/interfaces/IvfPqOptions/
- The Data Quarry, "Not all indexes are created equal" (brute-force limit = IVF-Flat, scale guidance) — https://thedataquarry.com/blog/vector-db-3/
- bge-reranker-v2-m3 (~568M XLM-RoBERTa-large, fp16) — https://huggingface.co/BAAI/bge-reranker-v2-m3 , https://bge-model.com/bge/bge_reranker_v2.html
- bge-reranker-v2-m3 throughput benchmark thread — https://github.com/FlagOpen/FlagEmbedding/issues/1088
- TEI fp16 self-host throughput notes — https://www.spheron.network/blog/self-host-embedding-reranker-tei-gpu-cloud/
- This repo: `rag/build_index.py`, `rag/retrieval/pipeline.py`, `rag/index/tabcl_lancedb/build_stats.json`
