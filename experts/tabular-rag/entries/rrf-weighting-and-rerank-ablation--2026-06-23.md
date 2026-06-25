---
topic: Weighted RRF of the two CORE channels (dense bge-m3 vs FTS/BM25) + methodology for the deferred rerank-on A/B (bge-reranker-v2-m3); dense-vs-lexical weighting for short structured-row queries
expert: tabular-rag-expert
date: 2026-06-23
sources:
  - https://www.elastic.co/search-labs/blog/weighted-reciprocal-rank-fusion-rrf
  - https://www.maxpetrusenko.com/blog/rrf-vs-weighted-fusion-for-hybrid-ranking
  - https://plg.uwaterloo.ca/~gvcormac/cormacksigir09  # Cormack et al. 2009 (RRF)
  - https://veerkhot.com/articles/bm25_vs_dense_vs_hybrid_retrieval.html
  - https://mbrenndoerfer.com/writing/hybrid-search-bm25-dense-retrieval-fusion
  - https://bge-model.com/bge/bge_reranker_v2.html
  - https://huggingface.co/BAAI/bge-reranker-v2-m3
  - https://www.runthismodel.com/models/bge-reranker-v2-m3
  - eval/run_eval.py + rag/retrieval/pipeline.py (this repo, Sprint 4/5)
confidence: medium-high   # WRRF formula + tuning method are well-established; the *optimal weights for our corpus* are unmeasured (the recommendation is a methodology, not a result)
---

# Weighted RRF (dense vs FTS) + rerank-on A/B methodology

## Key takeaways
- **S5 baseline to beat:** on our lexically-rich row serialization, **BM25/FTS slightly leads** the
  hybrid and dense channels (`i_fts` P@5 .900 / nDCG@10 .900 vs `iii_hybrid` .880 / .882 vs `ii_dense`
  .853 / .861). Dense only *wins* on genuine free-text (q18 novation: fts 1.0 / dense 0.0 / hybrid 0.5).
  So the right move is **not** "dense > FTS" — it is to **up-weight FTS in fusion globally** while keeping
  enough dense weight to rescue the free-text queries. This is exactly what weighted RRF buys us.
- **Weighted RRF formula (per-channel weight `w_i`):**
  `WRRF(d) = Σ_i  w_i · 1/(K + r_i(d))`, ranks 1-based, K the fusion constant (60 standard;
  Cormack et al. 2009 showed K∈[40,80] is non-critical). Unweighted RRF is the `w_i = 1` special case.
  Elastic, ParadeDB, and most hybrid stacks implement exactly this. **Weights multiply the per-channel
  rank contribution before summing.**
- **Our current fusion is UNWEIGHTED.** `iii_hybrid` uses LanceDB's built-in `RRFReranker(K=60)` over the
  built-in 2-channel hybrid, which gives dense and FTS **equal** weight and exposes **no** weight knob.
  To weight the two core channels we must run them as **two separate searches** (`mode="vector"` and
  `mode="fts"`, both already supported in `_channel_search`) and fuse them with the repo's own
  `_rrf_fuse` extended to accept per-list weights — *not* the built-in hybrid. `_rrf_fuse` is currently
  `Σ 1/(K+rank)`; the one-line change is `scores[uid] += w * 1.0/(k+rank)`.
- **Tuning method (the standard one): grid search on held-out queries.** Sweep a single relative weight
  `α` (dense) vs `(1−α)` (FTS), e.g. α∈{0.0,0.1,…,1.0}, scored by nDCG@10 + P@10 on `eval/queries.py`.
  Because we only have 2 core channels, it collapses to a **1-D sweep** — cheap and unambiguous. Optionally
  add per-channel `K` (dense and FTS can take different K), but the literature says weight matters far
  more than K. Watch out for **overfitting**: 30 queries is small, so prefer the *simplest* α that wins
  (and report per-dimension, since the free-text dim is where dense earns its weight).
- **Query-adaptive weighting beats a single static α** for mixed corpora (multiple sources confirm): the
  query parser already classifies queries (it extracts structured filters vs a free `semantic_string`).
  A cheap, defensible rule: **when the query reduced to mostly structured filters + lexical tokens, push α
  toward FTS; when the parse is dominated by a free `semantic_string` (few/no filters), push α toward
  dense.** This is a 1-feature router, not ML, and directly addresses S5's split finding.
- **Rerank-on A/B (deferred S5 configs v/vi) is the bigger expected lever** and is already wired:
  `eval/run_eval.py` defines `v_hybrid_rerank` and `vi_full` (cross-encoder on). They were **skipped on
  the laptop for thermal safety** (`--no-rerank`). Run them **on node1 (4090 24 GB)** with the
  cross-encoder in **fp16**; this is the clean test of how much `bge-reranker-v2-m3` lifts the
  filter+hybrid pipeline, and whether it recovers the q12/q24/q30 weak spots.

## Details

### 1. Why weighting (not channel-switching) is the right frame
S5 established that **structured pre-filters are the dominant precision lever** (filters-off collapses
P@5 .880→.553) and that, *given* the filters, FTS and dense are close with FTS slightly ahead. The two
core channels are **complementary, not redundant** — the canonical BM25-vs-dense result (and our own q18)
is that BM25 owns exact tokens (currency codes, ISINs, instrument names, "2027", "SONIA") while dense owns
paraphrase/semantics ("novation"→"unwind/assignment", "floating rate note"→"FRN"). Weighted RRF lets us
keep both and bias the mix toward the channel that wins on *this* corpus without discarding the other.

### 2. Concrete weighted-RRF path in this repo (no built-in hybrid)
```python
# pipeline change (sketch): replace the single mode="hybrid" call with two channels + weighted fuse
dense = self._channel_search(qvec, qtext, pred, candidate_k, mode="vector")   # cosine, RRF-able list
fts   = self._channel_search(qvec, qtext, pred, candidate_k, mode="fts")      # BM25 list
dense_order = [c["row_uid"] for c in dense]
fts_order   = [c["row_uid"] for c in fts]
fused = _rrf_fuse_weighted([(dense_order, alpha), (fts_order, 1.0 - alpha)], k=RRF_K)
```
where `_rrf_fuse_weighted` is `_rrf_fuse` with a per-list weight multiplier. This keeps the soft-filter
relaxation, provenance, per-channel score breakdown, and the optional TabICL/rerank stages unchanged —
only the core-channel fusion swaps from LanceDB's equal-weight `RRFReranker` to our weighted sum. Add a
new ablation config `iii_hybrid_w{alpha}` so the sweep runs through the existing harness.

### 3. Tuning protocol (drop-in for eval/run_eval.py)
1. Parse each of the 30 queries once (regex-only, deterministic) — already done in `run_eval.run`.
2. For α in a coarse grid {0.0,0.2,0.35,0.5,0.65,0.8,1.0}, run the weighted-hybrid config, score
   P@10 / nDCG@10 / MRR@10 aggregate **and** broken out by `dim` (esp. the free-text queries q18–q21,q25).
3. Pick the α that maximizes aggregate nDCG@10 **without** regressing the free-text dim below the
   all-dense point. Refine with a finer grid around the winner only if the surface is flat.
4. Re-confirm the choice with the cross-encoder **on** (interaction: a strong reranker can absorb a
   sub-optimal fusion weight, so tune α *with the production rerank setting*, then sanity-check α at
   rerank-off too).
5. Log every α point to MLflow (Sprint-7 server on node1) as its own run for an auditable sweep curve.

### 4. Rerank-on A/B methodology (the deferred v/vi)
- **Models/precision:** `bge-reranker-v2-m3` is **XLM-RoBERTa-large, ~568M params, 8192 ctx** (NOT the
  278M MiniLM figure some blogs quote — that conflates it with `bge-reranker-base`/ms-marco MiniLM).
  Load with `use_fp16=True` on the 4090; expect well under ~50 ms for small candidate batches on GPU.
- **Candidate depth is the cost knob.** Rerank latency is ~linear in `candidate_k` (S4 measured
  bge-reranker-v2-m3 ≈ 1.3 s @5 cands → 6.9 s @50 cands, fp32 on a *contended* GPU). So the A/B must
  **sweep `candidate_k` ∈ {20, 50, 100}** to find the precision/latency knee, not just on/off. The
  pipeline already batches all pairs into one `reranker().predict(pairs)` call — keep that (batched is
  far faster than per-pair).
- **What to measure:** `v_hybrid_rerank − iii_hybrid` and `vi_full − iv_hybrid_tabicl` on
  P@10 / nDCG@10 / MRR@10, plus the q12/q24 (tenor) and q30 ("unwound" vs "unwind") weak spots — the
  cross-encoder is the most likely component to fix the vocab/stemming gaps that BM25 misses. Keep the
  parse fixed across configs (regex-only) so only the rerank stage varies — `run_eval` already does this.
- **Expected outcome (hypothesis to test):** rerank gives a **larger and more consistent lift than fusion
  weighting**, because it re-scores with full query↔row cross-attention over the same serialized `text`.
  The open risk is that on a corpus where BM25+filters already hit P@5 .90, the headroom for rerank is
  thin — which is itself a useful, honest result. Run it; don't assume it.

## Open questions
- **What is the empirically optimal α (dense:FTS) on our 30-query set?** Unmeasured. Hypothesis from S5:
  α ≈ 0.3–0.4 (FTS-leaning) globally, higher dense weight for free-text queries. Needs the 1-D sweep.
- **Does query-adaptive α (filter-heavy→FTS, semantic-heavy→dense) beat the best static α** by enough to
  justify the routing logic on 30 queries? Likely yes per literature, but our set is small — verify.
- **Rerank `candidate_k` knee** for bge-reranker-v2-m3 fp16 on the 4090 at our P@5≈.90 starting point —
  where does extra depth stop paying for itself? Run on node1, log to MLflow.
- **Interaction between weighted fusion and rerank:** if the cross-encoder dominates, fusion weight may
  not matter (rerank reorders the union anyway). Tune α at rerank-off, then confirm it's still ≥ neutral
  with rerank-on.

## Sources
- Weighted RRF in Elasticsearch (formula, per-retriever weights) — https://www.elastic.co/search-labs/blog/weighted-reciprocal-rank-fusion-rrf
- RRF vs weighted fusion for hybrid ranking (tuning via grid search, query-aware weights) — https://www.maxpetrusenko.com/blog/rrf-vs-weighted-fusion-for-hybrid-ranking
- Cormack, Clarke, Buettcher 2009 — RRF original, K∈[40,80] non-critical — https://plg.uwaterloo.ca/~gvcormac/cormacksigir09
- BM25 vs dense vs hybrid (complementary strengths; exact tokens vs semantics) — https://veerkhot.com/articles/bm25_vs_dense_vs_hybrid_retrieval.html , https://mbrenndoerfer.com/writing/hybrid-search-bm25-dense-retrieval-fusion
- bge-reranker-v2-m3 (XLM-RoBERTa-large, ~568M, 8192 ctx, use_fp16) — https://bge-model.com/bge/bge_reranker_v2.html , https://huggingface.co/BAAI/bge-reranker-v2-m3 , https://www.runthismodel.com/models/bge-reranker-v2-m3
- This repo: `eval/run_eval.py` (configs v_hybrid_rerank/vi_full), `rag/retrieval/pipeline.py` (`_rrf_fuse`, `_channel_search`)
