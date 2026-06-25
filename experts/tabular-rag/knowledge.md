# tabular-rag-expert knowledge base

**Scope:** spreadsheet/tabular RAG — ingestion & serialization, embedding mixed text/date/number content,
hybrid retrieval (structured filters + dense text + optional TabICL channel), RRF fusion, cross-encoder
reranking, vector stores (LanceDB), and retrieval evaluation/ablation.

## Summary (what this expert currently knows)
_Seeded from project research; deepen with `seek_knowledge`._
- Architecture agreed: row-level primary index; core = structured pre-filters + dense text over row
  serialization (cross-table comparable); TabICL row-embedding channel = ablatable add-on. RRF fusion →
  cross-encoder rerank → rows + provenance.
- Numbers/dates are unreliable in text embeddings → serve them via structured filters; make filters soft.
- Candidate local models: bge-m3 / Fin-E5 (embed), bge-reranker-v2-m3 (rerank). Store: LanceDB (embedded).
- Reference: PORTAL (number tokenization, arXiv 2410.13516), HyST (hybrid, arXiv 2508.18048), HD-RAG
  (arXiv 2504.01346), task-agnostic tabular embeddings (arXiv 2511.14276).
- **LanceDB API verified on installed 0.33.0** (sentence-transformers 5.6.0; `tantivy` pkg not needed).
  Hybrid call: `tbl.search(q, query_type="hybrid", vector_column_name="vector", fts_columns="text")
  .where("<pred>", prefilter=True).rerank(reranker).limit(k).to_pandas()`. Built-in `RRFReranker(K=60,
  return_score="relevance")` is the default reranker (RRF `Σ 1/(K+rank)`, K capital). Built-in
  `CrossEncoderReranker(model_name="BAAI/bge-reranker-v2-m3", column="text", device="cuda")` for local
  cross-encoder rerank. Built-in hybrid fuses only **2 channels** (1 vector col + FTS); a 3rd TabICL
  channel = separate `query_type="vector"` search + **manual RRF** over the 2-3 lists.
- **FTS:** use native Lance FTS (`create_fts_index(col, use_tantivy=False)` — the 0.33 default); it
  supports **pre-filtering** (`.where(..., prefilter=True)`, prefilter default True). Legacy Tantivy FTS
  only post-filters. `create_scalar_index` per filter column; `tbl.optimize()` after writes.
- **Recommended models (download-once → offline via HF_HUB_OFFLINE=1):** embedder `BAAI/bge-m3`
  (dim 1024, max 8192, multilingual) as default; `FinanceMTEB/FinE5` (~4096-dim, 7B, instruct) as a
  heavy finance A/B; reranker `BAAI/bge-reranker-v2-m3`. RTX 4090 16GB is ample; benchmark rerank latency.
- **Serialization:** per-row `"<table>. Col: val | amount: 50,000,000 USD | maturing 2027-03-01"`;
  embed for semantics, keep authoritative numbers/dates/categoricals in typed scalar columns for `.where()`.
  ISO-normalize dates in both text and scalar col (enables lexical date-range filters).
- **Core-channel fusion is currently UNWEIGHTED** (LanceDB built-in `RRFReranker(K=60)`, equal dense/FTS).
  Weighted RRF = `Σ_i w_i/(K+r_i)`; to weight the two core channels, run dense (`mode="vector"`) + FTS
  (`mode="fts"`) separately and fuse with the repo's `_rrf_fuse` + a per-list weight. Tune one relative
  weight `α` (dense vs FTS) by **grid search on the 30-query set** (1-D sweep, score nDCG@10+P@10, break
  out the free-text dim). S5 prior: FTS-leaning (α≈0.3–0.4) globally, more dense weight on free-text.
  Query-adaptive α (filter/lexical-heavy→FTS, semantic-heavy→dense) likely beats a single static α.
  (entry: rrf-weighting-and-rerank-ablation--2026-06-23)
- **Rerank-on A/B is wired but unrun** (`eval/run_eval.py` configs `v_hybrid_rerank`, `vi_full`; skipped on
  the laptop for thermal). `bge-reranker-v2-m3` = **XLM-RoBERTa-large ~568M, 8192 ctx** (NOT 278M MiniLM).
  Run on node1 in **fp16**, sweep `candidate_k∈{20,50,100}` (rerank cost ~linear in pairs; S4: 1.3 s@5 →
  6.9 s@50 fp32 contended); the cross-encoder is the most likely fix for the q12/q24 tenor + q30 stem gaps.
- **ANN at our scale: use FLAT / brute-force, not IVF_PQ.** At ~7.5k rows × 1024-d an exact scan is
  sub-10 ms; PQ is lossy → pure downside here (it only "worked" in S4 because <256-row families fall back
  to flat + filters prune first). LanceDB taxonomy: IVF_FLAT/PQ/RQ/SQ + IVF_HNSW_{FLAT,PQ,SQ}; **HNSW is
  only an IVF sub-index, never top-level.** Switch to `IVF_PQ`+`refine_factor` or `IVF_HNSW_SQ` only at
  ~10k–1M+ rows. If keeping PQ, set `refine_factor` to recover recall. (entry: lancedb-ann-and-rerank-perf)
- **Embedder A/B (bge-m3 vs Fin-E5):** Fin-E5 = `e5-mistral-7b-instruct` finance fine-tune, **~7B/4096-d**,
  instruct-prefix required; FinMTEB SOTA (0.6767 overall, 0.7565 retrieval) **but bge-m3 is absent from
  FinMTEB → no head-to-head**, and MTEB↔FinMTEB rank correlation is insignificant (measure on OUR corpus).
  Fin-E5 fp16 ~14–15 GB → node1-only, doesn't co-reside on the 16 GB laptop; 4× vector storage; slower
  build. Our architecture (filter-dominant, FTS-leading) **caps the embedder's upside to the free-text
  queries** → expect ≈neutral aggregate, possible free-text-only lift. Consider **Qwen3-Embedding 0.6B/4B**
  (Apache-2.0, laptop-feasible) as a modern middle ground. Fair A/B = same serialization/FTS/filters, only
  the vector col changes, honour each model's instruction prefix. (entry: finance-embedder-ab-bge-m3-vs-fin-e5)

## Sprint 4 — RAG core built & verified (2026-06-22)
Built the end-to-end hybrid RAG over `data/` (synthetic + EDGAR real_sample). Code lives in `rag/`
(`ingest/spreadsheet_loader.py`, `embed/text_serializer.py` + `embed/tabicl_adapter.py`,
`query/parser.py`, `build_index.py`, `retrieval/pipeline.py`, `search_cli.py`); public surface
`from rag import search(query, k, use_tabicl=...)`.

**Index stats:** 7,486 rows from 24 files / 36 physical tables (after deduping the EDGAR `.csv` against
its `.xlsx`); families blotter 2340, edgar_facts 2426, positions 1980, term_sheet 358, instrument 170,
edgar_submissions 150, counterparty 62. LanceDB on disk **49 MB**. Indexes: `IVF_PQ(cosine)` on the
1024-d bge-m3 `vector`, native FTS on `text` (`use_tantivy=False`), 11 scalar indexes; `optimize()`.
Build time **618 s total**: bge-m3 embed **585 s** (dominant — GPU was shared with the concurrent
training sprint; batch 64, fp32), TabICL **30 s**, ingest 0.3 s, index write 3 s.

**What worked / verified:**
- **Family-aware canonicalization from the generator's `SYNONYMS`** (loaded dynamically from
  `scripts/gen_synthetic_corpus.py`, vendored fallback in `rag/ontology.py`): **100% header mapping,
  0 unmapped cols** across all 6 families and every drift variant (title/upper/snake/asis, shuffled
  order, synonyms like `term_sheet_ref→instrument_id`, `mtm_value→market_value`, `unreal_pl→unrealized_pnl`;
  the ambiguous bare `lei` resolves to `lei` only inside the counterparty family, `counterparty_lei`
  elsewhere). Detect family by header-overlap score + sheet-name hint. Per-column date-format inference
  (ISO / dd-mm vs mm-dd disambiguated from whole-column evidence / DD-Mon-YYYY / native Excel) → ISO;
  comma/`N/A`/`TBD` number parsing. Ingest of all 7,486 rows = **0.3 s**.
- **Canonical query "USD interest-rate swaps maturing in 2027 with notional over 50M": precision@10 =
  10/10**, every hit satisfies USD∧IRS∧2027∧>50M, provenance literally correct (cross-checked
  `term_sheets_03.xlsx::TermSheet::row76` raw cells = USD/IRS/2027-01-29/150,000,000 == returned #1).
  Ground-truth set in the corpus = 131 matching rows.
- **Soft filters work:** "EUR fixed bonds >10M under English law" → no such row exists, so the pipeline
  auto-dropped the lowest-priority clause (`governing_law`) and returned the best EUR FIXED_BOND >10M rows.
- **Query parser:** a deterministic **regex/heuristic pass owns the precision-critical filters**
  (currency, instrument kind via phrase map, `over 50M`→notional>5e7, `maturing in 2027`→maturity_year),
  Ollama `llama3.2:3b` (`format=<pydantic schema>`, temp 0) adds soft categoricals + semantic_string.
  Regex alone fully parsed the canonical query (all 4 filters) → LLM is optional.
- **TabICL channel is fully ablatable and works:** per-table 512-d row embeddings extracted for **36/36
  tables, 0 failures, 100% of rows** via the `clf.model_.row_interactor` forward hook (n_estimators=1,
  frozen per-table context, deterministic pseudo-label from a low-card categorical / notional quantiles).
  Used at query time as a **within-table "more-like-the-top-hit" neighbour expansion** fused by manual RRF
  (TabICL vectors are NOT cross-table comparable — only compared within the same `table_id`). Ablation on
  the canonical query: `use_tabicl=False` vs `True` gave **3/10 top-10 overlap, different order**, candidate
  pool 50→114, and **both kept 10/10 precision** — i.e. the channel measurably re-ranks/expands within the
  true-match set without breaking precision, and drops out cleanly when off.

**Latency (warm, single query, GPU shared):** retrieval core (hybrid + prefilter + TabICL fuse) is
**sub-100 ms** (0.02–0.10 s). The cost is the models: **bge-reranker-v2-m3 cross-encode ≈ 1.3 s (5 cands)
→ 6.9 s (50 cands)**; **Ollama 3B structured parse ≈ 7–14 s** (the dominant term when LLM is on). Query
bge-m3 embed ≈ 10–30 ms warm. ⇒ end-to-end ≈ 9–21 s with LLM, but **regex-only + rerank ≈ 1–8 s**, and
retrieval without rerank is ~0.1 s.

**API surprises / notes:**
- LanceDB 0.33 hybrid accepts an **explicit `.vector(qvec).text(qtext)`** on the hybrid query builder, so
  no embedding function needs to be registered with the table — we keep bge-m3 embedding fully under our
  control and still use the built-in `RRFReranker`. `.where(pred, prefilter=True)` filters correctly even
  with scalar indexes present (the old post-filter bug did NOT reproduce on 0.33).
- `IVF_PQ` is the default `create_index` and needs ≥256 rows to train (skips gracefully below that → flat
  search). PQ is lossy but precision@10 was still perfect here; for ~7.5k rows flat/HNSW would be exact —
  worth A/B in Sprint 5.
- `db.table_names()` is deprecated → use `list_tables()`.
- TabICL hook fires once per `predict` forward at `n_estimators=1`; reading `output[:, train_size:, :]`
  (query segment) and chunking the query at 512 rows handled the 2,426-row EDGAR table fine.

## Sprint 5 — RAG eval grown to 30 queries; TabICL channel conclusion LOCKED (2026-06-23)
Grew the labeled query set **3→30** in `eval/queries.py` (ground truth still derived
**programmatically** from the canonicalized corpus: each query carries a `predicate(fields, family)`
over the same `rag.ingest`+`rag.ontology` normalization the index is built from — no hand-picked row
ids; the predicate IS the documented intent). Spread: instrument / currency / maturity-year / notional
threshold / float-index / governing-law / status / counterparty / tenor / free-text, with a deliberate
small-|GT| ↔ large-|GT| mix (|GT| 5 → 316). Re-ran the 5-config ablation (`i_fts ii_dense iii_hybrid
iv_hybrid_tabicl s_hybrid_nofilter`) **rerank-off** (laptop thermal safety: query-embed + LanceDB
search only, no cross-encoder sweep) → `eval/results/metrics.{md,json}`.

**Aggregate (mean over 30 q, k=10):** i_fts P@5 .900 / nDCG@10 .900; ii_dense .853 / .861;
iii_hybrid .880 / .882; **iv_hybrid_tabicl .880 P@5, P@10 .830, MRR .904, nDCG@10 .871**;
s_hybrid_nofilter .553 / .511.

**LOCKED conclusion — TabICL within-table neighbour channel WASHES OUT (slightly negative):**
`iv − iii` = **P@10 −0.020, MRR +0.021, nDCG@10 −0.011, nDCG@5 +0.004, P@5 +0.000**. It reshuffles
**every** top-10 (mean overlap 6.7/10, 30/30 changed) yet aggregate barely moves; lowers P@10 on 5
queries (free-text/counterparty q18-21,q25 — precise dense hit diluted by same-table neighbours),
raises it on only 1 (q12), and costs **~3.3× latency** (27→89 ms). Matches arXiv 2511.14276 + the
Sprint-4 caveat: TabICL vectors are context-dependent and not cross-table comparable, so as a fused
retrieval channel they add no lift; down-weighting only slides iv→iii ⇒ optimal RRF weight ≈ **0**.
**Recommendation: TabICL OFF by default (`use_tabicl=False`), retained as an ablation-only toggle.**
The dominant precision lever is the **structured pre-filters** (turning them off — `s_hybrid_nofilter` —
collapses P@5 .880→.553). Secondary finding: BM25+prefilter (`i_fts`) edges hybrid on this lexically-rich
serialization; dense only *helps* on free-text (q18 novation: fts 1.0 / dense 0.0 / hybrid 0.5). Honest
weak spots exposed (P@10=0): q12/q24 (tenor "10Y/30Y" serialized but NOT regex-filtered and ≠ "10-year"
lexically → add tenor to the parser) and q30 ("unwound" query vs "unwind" in data → stem/vocab gap).
Should be logged to MLflow once Sprint-7 `make mlflow` lands (node1); local files are the source now.

## Sprint 11 — B3 audit: eval was a prefilter TAUTOLOGY; added ranking-discriminating queries (2026-06-24)
Index rebuilt to **7,492 rows** (`rag/index/tabcl_lancedb`; do not rebuild). Live numbers on the
original 30-query "tautology bulk" (rerank-off, CPU query-encode): i_fts P@5 .947 / nDCG@10 .955;
ii_dense .907 / .907; iii_hybrid .920 / .931; iv_hybrid_tabicl .920 P@5 / P@10 .860 / nDCG@10 .908;
s_hybrid_nofilter .473 / .481. **TabICL iv−iii = P@10 −0.033, nDCG@10 −0.023** (was −0.020 at S5's
7,486 rows — the LOCKED OFF-by-default verdict holds at the new row count). Filter-collapse
(`s_hybrid_nofilter`): P@5 .920→.473, nDCG@10 .931→.481 — prefilters remain the dominant precision lever.

**GT-circularity limitation (the B3 finding).** Ground truth in `eval/queries.py::build_ground_truth`
is derived from the SAME `rag.ingest`+`rag.ontology` canonicalization the retriever's regex parser turns
into the `.where()` prefilter. For ~24-25 of the original 30 queries the regex parse == the GT predicate,
so the prefilter `.where()` returns exactly the gold set and **dense/FTS/TabICL all tie** (P@10≈1.0 by
construction) — the high ~0.89 aggregate measured the FILTER, not RANKING, and the "TabICL no-lift"
verdict could barely be seen. Only the ~6 free-text/counterparty queries (q18-21,q29,q30) exercised
ranking. Note: tenor (q12/q24) is now regex-filtered, so it joined the tautology bulk too.

**B3 remediation — 12 additive RANKING-DISCRIMINATING queries (q31-q42, `RANKING_QUERY_IDS`).** GT stays
programmatic (same predicate-over-canonical-fields contract) but the surface text is written so the
regex parser extracts **no filter (10/12) or only a broad non-isolating currency filter (2/12)**, forcing
ranking to carry the result. Sub-categories: (A) PARAPHRASE ×6 — currency-words not codes
("dollar"≠USD), instrument/law/status/index periphrasis ("credit protection"→CDS, "laws of England"→
English, "called off"→CANCELLED, "sterling overnight index average"→SONIA), spelled-out thresholds
("one hundred million"); (B) FREE-TEXT ×4 over the ~32% comment/desk_commentary fields (back-to-back,
carry positive, fat-finger, credit exposure); (C) FILTER-WEAK ×2 (USD/EUR prefilter is broad, GT =
currency ∧ free-text-theme). All |GT|>0 (8–289).

**Result — channels now MEASURABLY differ where the tautology hid them.** Core-channel spread
(max−min over i_fts/ii_dense/iii_hybrid): tautology bulk nDCG@10 **0.048** vs ranking subset **0.227**
(~4.7×), P@10 0.053 vs 0.225. Ranking-subset (n=12) aggregates: i_fts P@10 .517/nDCG .530;
ii_dense .292/.303; iii_hybrid .442/.471; iv_tabicl .417/.452; s_nofilter .458/.484. Per-query signal:
- **Dense WINS on true synonym bridging** (no lexical overlap): q33 called-off→CANCELLED FTS .10 → dense
  .90; q31 dollar+rate-hedges→USD∧IRS FTS .00 → dense .40.
- **FTS WINS on free-text exact-phrase recall**: q40 credit-exposure dense .00 → FTS 1.00; q37 back-to-back
  dense .10 → FTS 1.00; q41 novated dense .10 → FTS 1.00.
- **Both FAIL (honest weak spots)**: q36 spelled-out ">100M" all 0.00 (confirms embeddings can't rank
  numerics → filters are mandatory) and q34 "credit protection"→CDS all 0.00 (periphrasis too far).
- **Unweighted RRF can wash a strong channel to zero**: q42 FTS .80 but iii_hybrid .00 (dead-dense
  list dragged the fusion) → measured motivation for the weighted/query-adaptive RRF backlog (FTS-leaning).
- **s_hybrid_nofilter ≈ iii_hybrid on the ranking subset** (.458 vs .442) — because 10/12 carry no useful
  filter anyway, confirming the inflated aggregate was prefilter-driven, not ranking-driven.

**TabICL verdict — HOLDS, now PROVEN on ranking-sensitive queries.** iv−iii on the ranking subset =
**P@10 −0.025, MRR −0.005, nDCG@10 −0.019** (vs tautology bulk −0.033 / −0.023). The channel adds **no
lift even where ranking is the deciding factor** (4.7× wider spread) — this STRENGTHENS the OFF-by-default
call (it's no longer un-testable). Default unchanged (`use_tabicl=False`, ablation-only toggle). Cost on
CPU ~2.6× latency (.089→.232 s). Full set (n=42) honest aggregate: iii_hybrid P@10 .764 (vs the
tautology-inflated .893) — the new set corrects the oversell. Stale `eval/results/run.log` (held S5's
0.880/−0.020) regenerated with live S11 numbers via `tee`. Files: `eval/queries.py` (+12 q, +RANKING_QUERY_IDS),
`eval/run_eval.py` (subset breakdown), `eval/results/metrics.{md,json}`, `run.log`.

## Open questions
- ~~Best row-serialization template~~ → key:value with family+sheet prefix, amount+ccy together, ISO dates;
  works well. Refine free-text weighting (blotter rows lack `float_index`, so semantic terms like "SONIA"
  only hit term sheets — see LLM-over-filter note below).
- ~~LanceDB hybrid search API / version~~ → ANSWERED 0.33.0 (explicit `.vector().text()` + RRFReranker).
- ~~`.where` prefilter vs scalar index on 0.33.0~~ → re-verified: prefilter works correctly with scalar
  indexes present; old post-filter bug did not reproduce.
- ~~Local Ollama structured-output for query→{filters,semantic_string}~~ → working (llama3.2:3b, pydantic
  schema, temp 0) BUT slow (7–14 s) and the 3B model **over-extracts** (e.g. inferred `book=RATES` for
  "rate swaps", which silently excludes term sheets since `book` is null there). Mitigations to try:
  regex-first / LLM-only-on-empty-regex, mark LLM categoricals as lower priority (already soft), cache.
- ~~**measure in Sprint 5:** TabICL channel retrieval *lift* with a labeled set~~ → **CLOSED/RESOLVED**
  (30-query ablation, Sprint-5 section): **washes out to slightly negative** (P@10 −0.020, nDCG@10 −0.011),
  optimal RRF fusion weight ≈ 0 ⇒ **OFF by default, ablation-only toggle, conclusion LOCKED**. Do not
  re-research TabICL-as-a-fused-retrieval-channel lift. (Only a *within-table re-ranking* objective — a
  different use — would be worth revisiting, and only against this same labeled set.)

### Live residual S5 follow-ups (researched 2026-06-23 — methodology grounded, results unmeasured)
- **Weighted RRF of the two CORE channels (dense bge-m3 vs FTS/BM25).** Current fusion is unweighted
  (`RRFReranker(K=60)`). Method: dense+FTS as separate channels → weighted `_rrf_fuse` (`Σ w_i/(K+r_i)`)
  → 1-D `α` grid search on the 30-query set (score nDCG@10+P@10, break out the free-text dim); S5 prior
  α≈0.3–0.4 (FTS-leaning), query-adaptive α likely beats static. **Unmeasured.**
  (entry: rrf-weighting-and-rerank-ablation--2026-06-23)
- **Rerank-on A/B (configs v/vi).** Wired but unrun (skipped on the laptop). Run on **node1 in fp16**,
  sweep `candidate_k∈{20,50,100}`; measure `v−iii`/`vi−iv` on P@10/nDCG@10/MRR + the q12/q24 tenor &
  q30 stem weak spots. bge-reranker-v2-m3 = ~568M XLM-R-large (not 278M). **Unmeasured.**
- **ANN exact-vs-PQ at 7.5k rows.** Predicted answer: **FLAT/brute-force is the right default** (exact,
  recall 1.0, sub-10 ms; PQ lossy with no speed benefit at this size). 3-way rebuild A/B (flat / IVF_PQ /
  IVF_PQ+refine) + `run_eval` on node1 to lock it. HNSW is only an IVF sub-index in LanceDB. **Unmeasured.**
- **bge-m3 vs Fin-E5 (vs Qwen3-Embedding 0.6B/4B).** Fin-E5 is 7B/4096-d, node1-only, instruct-prefixed,
  FinMTEB-SOTA but **no bge-m3 head-to-head exists** and our filter/FTS-led architecture caps the upside to
  the free-text queries → expect ≈neutral. Fair A/B = swap only the vector col, same serialization/FTS/
  filters, honour each model's query instruction. **Unmeasured.**
  (entry: finance-embedder-ab-bge-m3-vs-fin-e5--2026-06-23)
- **Latency/throughput:** cut rerank via fp16 + smaller `candidate_k` + single batched `predict` (already
  batched); cut embed throughput via fp16/larger batch (S4's 585 s/7.5k was GPU-contended). Measure fp16 on
  node1 (uncontended). (entry: lancedb-ann-and-rerank-perf--2026-06-23)
- **Parser gaps (own scope, from S5 weak spots):** add **tenor** ("10Y"/"30Y") to the regex parser
  (q12/q24 P@10=0) and handle stem/vocab mismatch ("unwound" vs "unwind", q30) — a cross-encoder may also
  absorb the latter (test in the rerank A/B).

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
| 2026-06-22 | LanceDB hybrid retrieval (vector+BM25+filter, RRF, cross-encoder) on installed 0.33.0 | entries/lancedb-hybrid-retrieval--2026-06-22.md | high |
| 2026-06-23 | Weighted RRF (dense vs FTS) tuning + deferred rerank-on A/B methodology (bge-reranker-v2-m3) | entries/rrf-weighting-and-rerank-ablation--2026-06-23.md | medium-high |
| 2026-06-23 | LanceDB ANN at 7.5k rows (flat vs IVF_PQ vs HNSW) + rerank latency reduction (fp16/candidate_k/batch) | entries/lancedb-ann-and-rerank-perf--2026-06-23.md | medium-high |
| 2026-06-23 | bge-m3 vs Fin-E5 (+ 2026 embedders) finance row A/B — trade-offs, FinMTEB evidence, fair offline protocol | entries/finance-embedder-ab-bge-m3-vs-fin-e5--2026-06-23.md | medium |
