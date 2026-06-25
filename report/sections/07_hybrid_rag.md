# The Hybrid Retrieval System

The retrieval system turns a folder of heterogeneous spreadsheets into a single searchable
index and answers a free-text query with the most relevant rows plus full provenance. It is
a hybrid of three retrieval signals — exact **structured pre-filters**, a **dense text**
channel, and a **lexical (BM25) FTS** channel — fused by Reciprocal Rank Fusion and
optionally refined by a cross-encoder. This section describes the index, the query path, the
fusion and rerank stages, and the evaluation that locked the system's two defining design
decisions: structured pre-filters are the dominant precision lever, and the TabICL channel
washes out and is off by default.

### 7.1 The index

The corpus is ingested, canonicalized, serialized, and embedded by `rag/build_index.py` into
a single LanceDB table (`rows`). On the current build (`rag/index/tabcl_lancedb/build_stats.json`):

- **7,492 rows** from **24 files / 36 physical tables**, deduplicated across families:
  `edgar_facts` 2426, `blotter` 2340, `positions` 1980, `term_sheet` 364, `instrument` 170,
  `edgar_submissions` 150, `counterparty` 62.
- One LanceDB record per row holds, together: the 1024-d **dense `vector`** (bge-m3), the
  **`text`** serialization, **typed scalar columns** (string/float/ISO-date/int — see
  `rag/ontology.py`), the 512-d **`tabicl_vector`** + `has_tabicl` flag, and provenance
  (`row_uid`, `file`, `sheet`, `row_index`, `table_family`, `table_id`).
- Three index types coexist (`build_index.py`, lines 159-174): a vector ANN index
  (`IVF_PQ(cosine)`) on `vector`; a **native Lance FTS** index on `text`
  (`create_fts_index(use_tantivy=False)`, which supports pre-filtering); and **11 scalar
  indexes** (`O.SCALAR_INDEX_COLS`: currency, instrument, status, book, governing_law,
  table_family, table_id, notional, maturity_date, maturity_year, isin). `tbl.optimize()`
  finalizes the writes.

Build time on an uncontended RTX 4090 was 147 s, dominated by bge-m3 embedding (135 s);
the index is ~98 MB on disk (including TabICL vectors). At this scale, vector scans are
sub-10 ms, so retrieval cost is dominated by the models, not the search.

### 7.2 Query parsing: regex-first, Ollama soft fallback

A free-text query is parsed into `{filters, semantic_string}` by `rag/query/parser.py`. The
parser is **regex-first**:

- A deterministic **regex/heuristic pass** (`_regex_pass`) owns every precision-critical
  field — currency, instrument kind (phrase map, e.g. "interest-rate swap" → `IRS`),
  notional threshold ("over 50M" → `notional > 5e7`), maturity year, **tenor** ("10Y" /
  "10-year" → `tenor = '10Y'`, via `_TENOR_RE`), float index (SOFR/SONIA/EURIBOR/€STR/...),
  governing law, status, and explicit identifiers (ISIN/CUSIP). These are authoritative;
  embeddings are unreliable on exactly this class of constraint.
- A local **Ollama `llama3.2:3b`** call is invoked **only as a fallback** — when the regex
  pass found *nothing* (a thin, purely-semantic query). It may add only low-priority **soft
  categoricals** (pinned to `priority 0`) and a cleaned semantic string; it is forbidden
  from emitting precision-critical fields (`_normalize_llm_filter`). This removes the
  earlier failure mode where the 3B model inferred `book=RATES` for "rate swaps" and silently
  excluded term sheets (which have a null `book`), and it eliminates the ~7-14 s LLM latency
  on the majority of queries that carry an explicit currency/instrument/threshold.

If Ollama is unavailable, the regex pass alone yields a usable structured query (graceful
degradation).

### 7.3 Structured pre-filters (soft)

Parsed filters become SQL predicates over the typed scalar columns and are applied as hard
`.where(pred, prefilter=True)` clauses on the LanceDB search (`pipeline.py::_filter_clause`,
`_channel_search`). Pre-filtering — narrowing *before* vector/FTS scoring — is what makes the
returned rows actually satisfy the structured intent (a USD IRS maturing 2027 with notional
> 50M), and it is the system's main precision lever.

Filters are made **soft** by progressive relaxation (`_apply_soft_filters`, lines 128-145):
clauses are sorted by `priority` (instrument > currency/float_index > year/tenor > notional >
governing_law > status), the full conjunction is tried first, and if it returns no rows the
**lowest-priority clause is dropped** and the search retried, until a non-empty result is
found or no clauses remain. So "EUR fixed bonds > 10M under English law", when no such row
exists, drops `governing_law` and returns the best EUR fixed-bond > 10M rows rather than
nothing.

### 7.4 Channels and RRF fusion

The two core text channels run inside a single LanceDB hybrid call
(`_channel_search(mode="hybrid")`): dense bge-m3 cosine search over `vector` and native FTS
over `text`, fused by the built-in `RRFReranker(K=60)`. The (optional) TabICL channel is a
separate within-table neighbour expansion (`_tabicl_expand`) fused by the repo's own
`_rrf_fuse`. All fusion is **Reciprocal Rank Fusion**:

$$\mathrm{score}(d) \;=\; \sum_{c}\frac{w_c}{K + \mathrm{rank}_c(d)},\qquad K = 60,$$

where $c$ ranges over the active channels and $\mathrm{rank}_c(d)$ is the 1-based rank of
document $d$ in channel $c$. The current build uses **unweighted** fusion ($w_c = 1$); a
weighted dense-vs-FTS sweep is identified as future work but unmeasured. RRF is rank-based,
so it fuses BM25 scores and cosine similarities without score normalization, and a document
missing from a channel simply contributes nothing from that channel.

### 7.5 Reranking and output

The fused candidate union (pool size `candidate_k = 50`) is optionally reranked by a local
**cross-encoder, `BAAI/bge-reranker-v2-m3`** (`pipeline.py::reranker`, `RERANKER_MODEL`),
which scores each `(query, row-text)` pair directly and reorders the head; any non-reranked
tail keeps fused order. The top-$k$ rows are returned with provenance (file / sheet /
row_index / table_family / table_id), the serialized text, reconstructed typed `fields`, and
a **per-channel score breakdown** (`hybrid_rrf`, `tabicl_sim`, `fused_rrf`, `cross`) for
auditability (lines 245-264). The public surface is
`rag.search(query, k, use_tabicl=..., use_reranker=..., retrieval_mode=..., apply_filters=...)`.

Retrieval core latency (warm, parse reused) is ~25-30 ms for the hybrid text path; the
cross-encoder rerank adds roughly 1.3 s (5 candidates) to 6.9 s (50 candidates) and is the
main end-to-end cost when enabled.

### 7.6 Evaluation and the locked ablation findings

The system is evaluated on a **30-query labelled set** (`eval/queries.py`) whose ground truth
is derived **programmatically** from the canonicalized corpus — each query carries a
`predicate(fields, family)` over the same normalization the index is built from, so the
predicate *is* the documented intent (no hand-picked row ids). The set spans instrument /
currency / maturity-year / notional-threshold / float-index / governing-law / status /
counterparty / tenor / free-text dimensions, with a deliberate small-to-large $|GT|$ mix
($|GT|$ from 4 to 274). All configs reuse a single regex-only parse and differ *only* in the
retrieval channel / fusion (`eval/run_eval.py`); the reported run is **rerank-off** (the
cross-encoder A/B is wired but deferred to node1 for thermal safety on the laptop). Results
are in `eval/results/metrics.{md,json}`; $k = 10$, candidate pool 50.

**Aggregate (mean over 30 queries, $k = 10$):**

| config | P@5 | P@10 | MRR@10 | nDCG@10 | lat (s) |
|---|---|---|---|---|---|
| i_fts (BM25 + filters) | 0.947 | 0.923 | 0.944 | 0.955 | 0.024 |
| ii_dense (bge-m3 + filters) | 0.907 | 0.870 | 0.911 | 0.907 | 0.024 |
| iii_hybrid (dense+FTS, RRF, filters) | 0.920 | 0.893 | 0.939 | 0.931 | 0.027 |
| iv_hybrid_tabicl (iii + TabICL) | 0.920 | 0.860 | 0.933 | 0.908 | 0.093 |
| s_hybrid_nofilter (filters OFF) | 0.473 | 0.473 | 0.543 | 0.481 | 0.031 |

Recall@k is small by construction (many queries have $|GT| \gg k$) and is reported in
`metrics.md` but is not the primary signal; precision@k, MRR and nDCG are.

**Finding 1 — structured pre-filters are the dominant precision lever.** Turning the
pre-filters off (`s_hybrid_nofilter`, a pure-semantic baseline) **collapses precision@5 from
0.920 to 0.473** (P@10 0.893 → 0.473; nDCG@10 0.931 → 0.481). No embedding or fusion choice
comes close to this effect: precision on this corpus comes from applying the parsed query's
exact metadata predicates, exactly as the architecture intended. Note also that on this
lexically-rich serialization, BM25-plus-filters (`i_fts`) marginally *edges* the full hybrid;
dense only helps on free-text queries (e.g. q18 "novation": FTS 1.0 / dense 0.0 / hybrid 0.5),
which is why the hybrid is retained.

**Finding 2 — the TabICL channel washes out and is OFF by default.** Adding the within-table
TabICL neighbour-expansion channel (`iv − iii`) is **slightly negative**: **P@10 −0.033**,
P@5 +0.000, MRR@10 −0.006, nDCG@10 −0.023. It **reshuffles every result** (mean top-10
overlap 6.5/10; the top-10 changed on 30/30 queries) yet the aggregate barely moves; it
*lowers* P@10 on 6 queries (mostly free-text / counterparty — q11, q18, q20, q21, q25, q29,
where a precise dense hit is diluted by same-table neighbours) and *raises* it on none, while
costing **~3.4× retrieval latency** (27 ms → 93 ms). This matches the structural caveat from
Section 3b and arXiv 2511.14276: TabICL vectors are context-dependent and not cross-table
comparable, so down-weighting the channel only slides `iv` back toward `iii`, i.e. the optimal
RRF fusion weight is effectively **0**. **Conclusion (locked): keep TabICL off by default
(`use_tabicl=False`), retained only as an ablation toggle.** Revisiting it would require a
different objective (within-table *re-ranking*, not cross-table fusion).

**Tenor fix (q12/q24).** The two tenor queries were previously hard failures (P@10 = 0):
"10Y" / "30Y" were serialized but not parsed, and do not match "10-year" lexically. Adding a
tenor pattern to the regex parser (`_TENOR_RE`, canonicalizing to `<n>Y` to equal the stored
`tenor` scalar) fixed both: in the current run **q12 (10Y IRS) reaches P@10 = 1.000** and
**q24 (30Y, $|GT|$ = 5) reaches P@10 = 0.500 with all 5 ground-truth rows recovered** (its
P@10 is capped at 0.5 because only 5 relevant rows exist for $k = 10$). The remaining
free-text weak spot is **q30 ("unwound")**, still P@10 = 0 due to a stem/vocabulary mismatch
("unwound" in the query vs "unwind" in the data) — a candidate target for the deferred
cross-encoder rerank A/B.
