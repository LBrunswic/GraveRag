---
topic: Fully-local hybrid RAG over tabular rows with LanceDB (vector + BM25/FTS + metadata pre-filter, RRF fusion, local cross-encoder rerank)
expert: tabular-rag-expert
date: 2026-06-22
sources:
  - https://docs.lancedb.com/search/hybrid-search
  - https://docs.lancedb.com/search/full-text-search
  - https://lancedb.github.io/lancedb/python/python/
  - https://huggingface.co/BAAI/bge-m3
  - https://huggingface.co/BAAI/bge-reranker-v2-m3
  - https://huggingface.co/FinanceMTEB/FinE5
  - https://arxiv.org/abs/2502.10990  # FinMTEB
  - https://plg.uwaterloo.ca/~gvcormac/cormacksigir09  # RRF (Cormack et al. 2009)
  - introspection of installed lancedb 0.33.0 / sentence-transformers 5.6.0 in `tabcl` env
confidence: high   # API verified against the actually-installed lancedb 0.33.0; model/latency claims medium
---

# LanceDB hybrid retrieval for tabular rows — verified against installed 0.33.0

## Key takeaways
- **Installed versions (tabcl env, verified):** `lancedb==0.33.0`, `sentence-transformers==5.6.0`.
  The `tantivy` Python package is **not installed and not needed** — in 0.33.0
  `create_fts_index(..., use_tantivy=False)` is the **default**, i.e. the Rust-native Lance FTS is
  used. Native FTS is the one we want because it supports **pre-filtering** (Tantivy FTS only
  post-filters).
- **Hybrid search call shape (exact, 0.33.0):**
  ```python
  tbl.search(query_text, query_type="hybrid",
             vector_column_name="vector", fts_columns="text")
     .where("currency = 'USD' AND maturity_date >= '2027-01-01'", prefilter=True)
     .rerank(reranker)          # default reranker = RRFReranker(); default normalize="score"
     .limit(20)
     .to_pandas()
  ```
  When `query_type="hybrid"`, `search()` accepts a **string** and internally runs both the dense
  vector search (on `vector_column_name`) and the BM25 FTS search (on `fts_columns`), then fuses.
- **RRF fusion is built in.** `from lancedb.rerankers import RRFReranker`; signature is
  `RRFReranker(K: int = 60, return_score="relevance")` — note the parameter is a **capital `K`**,
  default **60** (Cormack et al. 2009; choice in [40,80] is non-critical). Formula:
  `score(d) = Σ_lists 1/(K + rank_list(d))`, rank 1-based.
- **Local cross-encoder rerank is built in too.** `from lancedb.rerankers import CrossEncoderReranker`;
  `CrossEncoderReranker(model_name="BAAI/bge-reranker-v2-m3", column="text", device="cuda")`. It scores
  `(query, row[column])` pairs with a sentence-transformers `CrossEncoder` under the hood. Pass it into
  `.rerank(...)` to replace RRF with cross-encoder reranking on the fused candidate set.
- **Recommended local models:**
  - Embedder: **`BAAI/bge-m3`** — dim **1024**, max **8192** tokens, multilingual (100+ langs),
    one-time download then fully offline. Good default; cross-table comparable.
  - Optional finance-specialized embedder: **`FinanceMTEB/FinE5`** (a.k.a. Fin-E5; the public weights
    are an e5-mistral-7b-instruct fine-tune, **dim ~4096**, ~7B params → heavy, needs prompt/instruct
    formatting). SOTA on FinMTEB but much larger than bge-m3. Treat as an A/B upgrade, not the default.
  - Reranker: **`BAAI/bge-reranker-v2-m3`** (~278M? see open Q on size; trained on bge-m3, multilingual,
    max 8192). ~**50–100 ms** for a small batch on a single modern GPU (our RTX 4090 16 GB is ample).
- **Hard numeric/date/categorical filters** are the precision lever embeddings lack — apply them with
  `.where("<SQL-like predicate>", prefilter=True)`. `prefilter=True` is the **default** on the query
  builder (`LanceQueryBuilder.where(self, where, prefilter=True)`). Make them soft by retrying with
  relaxed predicates on empty results.
- **3-channel fusion (dense text + BM25 + TabICL):** LanceDB's built-in `query_type="hybrid"` fuses
  exactly **two** channels (one vector column + FTS). For a third TabICL vector channel, run it as a
  separate `query_type="vector"` search on a second vector column and **fuse the 2–3 ranked lists with
  your own RRF** (same `1/(K+rank)` sum), then optionally cross-encoder rerank the union. Don't rely on
  the built-in hybrid for >2 channels.

## Details

### 1. Table schema, indexes (vector + native FTS + scalar)
Create one row-level table with a `vector` column (dim 1024 for bge-m3), a `text` column holding the
serialized row (used for BM25 *and* as the cross-encoder rerank input), and typed scalar metadata
columns for filtering. Verified signatures from the installed build:

```
Table.search(query=None, vector_column_name=None, query_type='auto',
             ordering_field_name=None, fts_columns=None)
Table.create_fts_index(field_names, *, ordering_field_names=None, replace=False,
             writer_heap_size=1<<30, use_tantivy=False, tokenizer_name=None,
             with_position=False, base_tokenizer='simple', language='English',
             max_token_length=40, lower_case=True, stem=True, remove_stop_words=True,
             ascii_folding=True, ngram_min_length=3, ngram_max_length=3,
             prefix_only=False, wait_timeout=None, name=None)
LanceQueryBuilder.where(self, where, prefilter=True)
LanceHybridQueryBuilder.rerank(self, reranker=RRFReranker(), normalize='score')
```

```python
import lancedb, pyarrow as pa
from lancedb.rerankers import RRFReranker, CrossEncoderReranker
from sentence_transformers import SentenceTransformer

EMB = SentenceTransformer("BAAI/bge-m3")          # dim 1024, offline after first download
DIM = 1024

db = lancedb.connect("./tabcl_index")
schema = pa.schema([
    pa.field("vector", pa.list_(pa.float32(), DIM)),
    pa.field("text", pa.string()),                 # serialized row -> BM25 + rerank input
    pa.field("row_uid", pa.string()),
    pa.field("file", pa.string()),
    pa.field("sheet", pa.string()),
    pa.field("row_idx", pa.int64()),
    pa.field("currency", pa.string()),             # categorical filter
    pa.field("amount", pa.float64()),              # numeric filter
    pa.field("maturity_date", pa.string()),        # ISO date string -> lexical range filter ok
])
tbl = db.create_table("rows", schema=schema)
# ... add rows with EMB.encode(text, normalize_embeddings=True) ...

tbl.create_index(metric="cosine", vector_column_name="vector")  # ANN (IVF/HNSW) on the vector col
tbl.create_fts_index("text")            # native FTS (use_tantivy=False default) -> supports prefilter
# scalar indexes speed up .where(); create per filterable column:
tbl.create_scalar_index("currency"); tbl.create_scalar_index("amount")
tbl.optimize()                          # fold new rows into indexes after writes
```

### 2. Hybrid query with metadata pre-filter + RRF, then cross-encoder rerank
```python
q = "USD bonds over 50M maturing after 2027"
qvec = EMB.encode(q, normalize_embeddings=True)

# RRF (default) — rank-based, no score calibration needed:
rrf = RRFReranker(K=60)
hits = (tbl.search(q, query_type="hybrid",
                   vector_column_name="vector", fts_columns="text")
           .where("currency = 'USD' AND amount > 50000000 "
                  "AND maturity_date >= '2027-01-01'", prefilter=True)
           .rerank(rrf)
           .limit(50)
           .to_pandas())

# Or cross-encoder rerank the fused candidates for higher precision:
ce = CrossEncoderReranker(model_name="BAAI/bge-reranker-v2-m3", column="text", device="cuda")
hits = (tbl.search(q, query_type="hybrid",
                   vector_column_name="vector", fts_columns="text")
           .where("currency = 'USD'", prefilter=True)
           .rerank(ce)
           .limit(20)
           .to_pandas())
```
Notes:
- `.rerank(reranker, normalize=...)` on the hybrid builder defaults to `normalize="score"`; pass
  `normalize="rank"` if vector-distance and BM25 score scales diverge badly. RRF itself is rank-based so
  the normalize choice matters most for non-RRF rerankers.
- Result rows carry per-channel scores plus a fused `_relevance_score`, which we can surface for the
  auditability requirement (file / sheet / row_idx / matched columns / per-channel score breakdown).
- `.where(..., prefilter=True)` filters the candidate set *before* ANN/FTS scoring (precision lever);
  `prefilter=False` post-filters. Native FTS (0.33 default) supports both; legacy Tantivy FTS only
  post-filters — another reason to keep `use_tantivy=False`.

### 3. Manual 3-way RRF (dense text + BM25 + TabICL channel)
```python
def rrf_fuse(ranked_lists, K=60, key="row_uid"):
    scores = {}
    for lst in ranked_lists:                 # each lst = ordered list of row dicts (best first)
        for rank, row in enumerate(lst, start=1):
            scores[row[key]] = scores.get(row[key], 0.0) + 1.0 / (K + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

dense = tbl.search(qvec, query_type="vector", vector_column_name="vector").where(flt).limit(100).to_list()
bm25  = tbl.search(q,    query_type="fts",    fts_columns="text").where(flt).limit(100).to_list()
tabicl= tbl.search(tvec, query_type="vector", vector_column_name="tabicl_vec").where(flt).limit(100).to_list()
fused = rrf_fuse([dense, bm25, tabicl], K=60)     # then cross-encoder rerank the top union
```
This keeps the TabICL channel cleanly ablatable (the agreed requirement): drop it from the list and the
rest is unchanged.

### 4. Row serialization for embedding (mixed text/date/number)
Current best practice (2025) is to turn each row into a compact, self-describing **key: value** string
rather than embedding raw cells; numbers/dates are unreliable in dense vectors, so carry them mainly as
text *context* and authoritatively as **scalar filter columns**. Practical template per row:
```
"<sheet/table name>. <Col1>: <val1> | <Col2>: <val2> | <amount>: 50,000,000 USD | maturing 2027-03-01"
```
- Include the table/sheet name (cross-table context), canonical column names, and units/currencies
  inline so BM25 can match "USD", "2027", instrument names, etc.
- Normalize dates to ISO (`YYYY-MM-DD`) in both the text and the scalar column → enables lexical range
  `.where()` on date strings.
- Keep the *authoritative* numeric/date/categorical values in typed scalar columns for `.where()`;
  the embedding handles fuzzy semantics, filters handle exactness.
- This matches the project's PORTAL/HyST framing: serialize for semantics, filter for precision.

### 5. Offline / download-once
`SentenceTransformer("BAAI/bge-m3")` and `CrossEncoder("BAAI/bge-reranker-v2-m3")` download from the HF
hub on first use, then run fully offline. For the offline target, pre-download once and set
`HF_HUB_OFFLINE=1` (and `TRANSFORMERS_OFFLINE=1`) at serve time, or point at a local snapshot dir.
LanceDB's `CrossEncoderReranker` uses `trust_remote_code=True` by default — fine for BAAI rerankers.

## Open questions
- Exact param count of `bge-reranker-v2-m3` (sources say it's built on bge-m3/XLM-R-large, ~560M;
  one secondary source said 278M — verify before quoting). Latency 50–100 ms/batch on GPU is a
  secondary-source estimate; **benchmark on the RTX 4090 in Sprint 4/5** with our real candidate-set
  sizes (e.g. rerank top-50 → measure ms).
- bge-m3 vs FinE5 retrieval lift on *our* finance/legal rows — FinE5 is ~4096-dim and 7B (heavy,
  instruct-formatted); measure whether the FinMTEB win transfers to row-level retrieval before adopting.
- Whether to use IVF_PQ vs HNSW for the ANN index at our corpus size; LanceDB `create_index` defaults
  may differ by version — confirm chosen index type and `nprobes`/`refine_factor` tuning empirically.
- Confirm `create_scalar_index` interaction with FTS prefilter (there are older GitHub issues about
  `where` being ignored when a scalar index exists on the FTS column — re-verify on 0.33.0).
- TabICL channel: does a per-table, context-dependent embedding fuse usefully via global RRF, or does it
  need per-table normalization? (A/B in Sprint 5.)

## Sources
- LanceDB Hybrid Search docs — https://docs.lancedb.com/search/hybrid-search
- LanceDB Full-Text Search docs — https://docs.lancedb.com/search/full-text-search
- LanceDB Python API ref — https://lancedb.github.io/lancedb/python/python/
- Installed-version introspection: `lancedb 0.33.0`, `sentence-transformers 5.6.0` (tabcl env)
- BAAI/bge-m3 model card — https://huggingface.co/BAAI/bge-m3
- BAAI/bge-reranker-v2-m3 model card — https://huggingface.co/BAAI/bge-reranker-v2-m3
- FinanceMTEB/FinE5 + FinMTEB — https://huggingface.co/FinanceMTEB/FinE5 , https://arxiv.org/abs/2502.10990
- RRF: Cormack, Clarke, Buettcher 2009 — https://plg.uwaterloo.ca/~gvcormac/cormacksigir09
