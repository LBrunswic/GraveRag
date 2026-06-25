---
topic: bge-m3 vs Fin-E5 (and 2026 retrieval embedders) on finance/trading-floor rows — expected trade-offs, MTEB/FinMTEB evidence, and a fair offline A/B on our corpus
expert: tabular-rag-expert
date: 2026-06-23
sources:
  - https://arxiv.org/abs/2502.10990            # FinMTEB (EMNLP 2025)
  - https://arxiv.org/html/2502.10990v1
  - https://aclanthology.org/2025.emnlp-main.179.pdf
  - https://huggingface.co/FinanceMTEB/FinE5
  - https://huggingface.co/BAAI/bge-m3
  - https://awesomeagents.ai/leaderboards/embedding-model-leaderboard-mteb-march-2026/
  - https://milvus.io/blog/choose-embedding-model-rag-2026.md
  - https://deeprightai.substack.com/p/best-embedding-models-for-financial
  - rag/embed/text_serializer.py + eval/run_eval.py (this repo)
confidence: medium   # FinMTEB/Fin-E5 numbers are primary; the *lift on our row-level corpus* is unmeasured and the architecture (FTS-led, filter-dominated) makes a large embedder win unlikely here — this entry is a methodology + expectation, not a result
---

# bge-m3 vs Fin-E5 (+ 2026 embedders) — offline A/B on our rows

## Key takeaways
- **Fin-E5 is a heavy, finance-specialized 7B model.** It is `e5-mistral-7b-instruct` fine-tuned on a
  persona-based synthetic finance dataset; **~7B params, ~4096-dim**, instruct-formatted (needs a task
  instruction prefix on the **query** side). It is **SOTA on FinMTEB: 0.6767 overall, 0.7565 on retrieval**
  (vs base e5-mistral 0.6449 retrieval), and domain-adapted models beat general-purpose ones across the
  board on FinMTEB.
- **But FinMTEB does NOT include bge-m3**, so there is **no head-to-head number** for our default. The
  comparison Fin-E5 reports is vs *general* e5-mistral-7b, not vs bge-m3. So adopting Fin-E5 on the basis
  of "it's finance SOTA" would be extrapolating past the evidence.
- **The headline FinMTEB finding cuts both ways:** general-MTEB rank is a **poor predictor** of
  finance-task rank (Spearman between MTEB and FinMTEB rankings statistically insignificant, p>0.05; the
  *domain* factor explains more variance than the *model* factor, p<0.001). This is the strongest argument
  **for** testing a finance model — and equally the reason we **must measure on OUR corpus**, because
  FinMTEB's documents (news, filings, reports) are prose, whereas our "documents" are **templated
  single-row key:value serializations** ("blotter. ccy: USD | notional: 50,000,000 | maturing 2027-…").
  Neither MTEB nor FinMTEB tests that distribution, so neither leaderboard transfers cleanly.
- **Our architecture caps the upside of a better embedder.** S5 showed (a) structured pre-filters are the
  dominant precision lever, and (b) **FTS/BM25 already edges dense** on this lexically-rich serialization.
  Dense only wins on genuine free-text (q18 novation). So a stronger embedder can realistically only move
  the **dense channel's contribution on the free-text queries** (q18–q21, q25) — a minority of the set.
  Expect a **small** aggregate lift at best; the honest hypothesis is "≈neutral on P@10, maybe +nDCG on
  free-text." Worth measuring, not worth assuming.
- **Cost/feasibility:** Fin-E5 fp16 ≈ ~14–15 GB just for weights → **does not comfortably co-reside** with
  the bge-reranker (~1.1 GB) + LanceDB + headroom on the **16 GB laptop** (S6 demo peaked ~8.5 GB with
  bge-m3). It fits on **node1 (24 GB)** but slows index build (7B encoder vs bge-m3's 585 s for 7.5k rows
  on a contended GPU → expect materially longer) and raises serve-time query-embed latency. The 4096-d
  vectors also ~4× the index/vector storage. bge-m3 (1024-d, ~568M, MIT) remains the practical default.
- **A modern middle ground worth A/B-ing instead of jumping to 7B:** **Qwen3-Embedding** (0.6B / 4B / 8B;
  8B is #1 multilingual MTEB ~70.58, 32K ctx) gives most of the quality of a big model at a fraction of
  Fin-E5's footprint — the **0.6B/4B** variants are realistic laptop-friendly upgrades over bge-m3 to test
  alongside Fin-E5. Note raw MTEB average ≠ retrieval score (e.g. NV-Embed-v2 72.31 avg but 62.65
  retrieval), so **rank candidates by retrieval sub-score, not the headline average.**

## Details

### 1. The three candidates to A/B (and why)
| Model | Params / dim | License | Role | Footprint on us |
|---|---|---|---|---|
| **bge-m3** (default) | ~568M / 1024 | MIT | incumbent; dense+sparse+multivec, 8192 ctx, 100+ langs | ~8.5 GB demo peak; 585 s embed/7.5k (contended) |
| **Fin-E5** | ~7B / 4096 | (e5-mistral lineage) | finance-SOTA upper anchor; instruct-formatted | ~14–15 GB fp16; node1-only; slow build; 4× storage |
| **Qwen3-Embedding-0.6B / 4B** | 0.6B/4B / large | Apache-2.0 | modern general upgrade, laptop-feasible | small→mid; strong MTEB retrieval |

### 2. Fair offline A/B protocol (one-variable-at-a-time)
The only honest comparison rebuilds the index per embedder and holds **everything else fixed**:
1. **Same serialization** (`rag/embed/text_serializer.py`) — identical `text` per row for all models.
2. **Same FTS + scalar indexes + soft-filter logic** — only the `vector` column changes. This isolates the
   *dense channel*; FTS and filters are model-invariant, so any delta is attributable to the embedder.
3. **Honour each model's input contract:** Fin-E5 (and Qwen3) are **instruct** models — apply the model's
   prescribed **query instruction prefix** (e.g. "Represent this finance query for retrieving relevant
   rows:") at *query* time and the document-side convention at *index* time. **Skipping the instruction
   is the #1 way to make an instruct model look falsely bad** — it's an unfair A/B otherwise. bge-m3 needs
   no prefix.
4. **Normalize embeddings** (cosine) consistently; match the vector dtype/metric across builds.
5. Run `eval/run_eval.py` configs `ii_dense` and `iii_hybrid` per model; compare **P@10 / nDCG@10 / MRR@10
   aggregate AND broken out by `dim`**, with special attention to the **free-text queries (q18–q21, q25)**
   where dense is the only lever, and to whether a finance model fixes q30 ("unwound"↔"unwind") that BM25
   stems away.
6. Record build time, query-embed latency, GPU peak, and index size per model — the decision is
   **quality lift vs cost**, not quality alone. Log each build as an MLflow run (node1, Sprint 7).

### 3. Expected outcome (hypothesis, to be tested — not a result)
- **Aggregate:** small/neutral. Filters + FTS already carry precision; the embedder only re-weights the
  dense channel, which is the minority contributor here.
- **Free-text dim:** the most likely place to see a Fin-E5/Qwen3 win (semantic paraphrase: novation,
  unwind, assignment, tenor synonyms). If a finance model lifts q18–q21/q25 nDCG without regressing the
  filter-driven queries, that's the case for keeping it as an **optional A/B embedder** (mirroring the
  TabICL toggle pattern), **not** flipping the default — given the 16 GB/latency cost.
- **Decision rule:** adopt a heavier embedder as default **only** if it gives a *consistent* aggregate
  nDCG@10 lift that survives rerank-on, on node1, justifying the build-time/latency/storage hit. Otherwise
  keep bge-m3 default and expose the finance model behind a flag for the free-text-heavy use case.

### 4. Caveats specific to our data
- Our rows are **short, templated, numeric/categorical-dense** — exactly the regime where dense embeddings
  are weakest (numbers/dates unreliable in text vectors; we already serve those via scalar filters). A 7B
  finance model trained on *prose* finance text may not transfer its edge to key:value rows.
- The synthetic corpus + EDGAR facts are partly QA-derived; FinMTEB's gains are on news/filings/reports.
  Don't assume FinMTEB's +4.5% transfers — measure.
- 4096-d vectors change ANN economics (see the LanceDB-ANN entry): at 7.5k rows still flat/exact, but
  storage and query-embed dominate more.

## Open questions
- **bge-m3 vs Fin-E5 vs Qwen3-Embedding on OUR row corpus** — fully unmeasured; the A/B above is the task.
  Strong prior: ≈neutral aggregate, possible free-text-only lift.
- **Correct instruction prefix for Fin-E5 / Qwen3** at index vs query time — pull from each model card and
  apply symmetrically; an unfair prefix invalidates the A/B.
- **Is a smaller finance model available** (Fin-E5 is 7B; is there a 0.3–1B finance-tuned retriever with a
  permissive license) that fits the laptop? Check FinMTEB leaderboard updates beyond the 15 models in the
  paper.
- **Does any newer 2026 general embedder (Qwen3-Embedding, Gemini-Embedding-001 if it had an offline
  variant, NV-Embed) beat bge-m3 on our free-text queries** while staying offline + laptop-feasible?
  Rank by *retrieval* sub-score, not MTEB average.

## Sources
- FinMTEB paper (Fin-E5 0.6767 overall / 0.7565 retrieval; MTEB↔FinMTEB rank correlation insignificant; domain>model variance) — https://arxiv.org/abs/2502.10990 , https://arxiv.org/html/2502.10990v1 , https://aclanthology.org/2025.emnlp-main.179.pdf
- Fin-E5 model card (e5-mistral-7b-instruct fine-tune, finance SOTA) — https://huggingface.co/FinanceMTEB/FinE5
- bge-m3 model card (1024-d, 8192 ctx, dense+sparse+multivec, MIT) — https://huggingface.co/BAAI/bge-m3
- MTEB leaderboard March 2026 (Qwen3-Embedding-8B #1 multilingual ~70.58; retrieval ≠ avg) — https://awesomeagents.ai/leaderboards/embedding-model-leaderboard-mteb-march-2026/
- Milvus "best embedding model for RAG 2026" (Qwen3 variants, bge-m3 workhorse) — https://milvus.io/blog/choose-embedding-model-rag-2026.md
- Finance RAG embedding guide 2025 — https://deeprightai.substack.com/p/best-embedding-models-for-financial
- This repo: `rag/embed/text_serializer.py`, `eval/run_eval.py`
