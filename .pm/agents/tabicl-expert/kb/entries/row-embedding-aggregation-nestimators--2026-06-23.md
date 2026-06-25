---
topic: Aggregating per-row TabICL embeddings when n_estimators>1 (average vs force n_estimators=1 vs call model_ directly) + preprocessing best practice
expert: tabicl-expert
date: 2026-06-23
sources:
  - https://arxiv.org/html/2511.14276v2
  - https://github.com/ContactSoftwareAI/TabEmbedBench
  - "Local: external/tabicl/src/tabicl/_model/interaction.py (RowInteraction CLS) + tabicl.py (row_interactor)"
  - "Local: external/tabicl/src/tabicl/_sklearn/classifier.py (EnsembleGenerator, TransformToNumerical)"
  - "Local: rag/embed/tabicl_adapter.py (our existing n_estimators=1 + hook implementation)"
confidence: high
---
# Row-embedding aggregation under n_estimators>1 + preprocessing

## Key takeaways
- **Canonical default: force `n_estimators=1` + a fixed `random_state`** and hook
  `clf.model_.row_interactor` → one deterministic 512-d vector per row. This is what our
  `rag/embed/tabicl_adapter.py` already does and is the reproducible, lowest-surprise choice. Each
  ensemble member is a **different feature shuffle + normalization view** (the `EnsembleGenerator`), so
  with `n_estimators>1` the hook fires once per member and yields *different* 512-d vectors for the same
  physical row — there is no built-in canonical aggregation inside TabICL.
- **If you want robustness over an arbitrary single view: average L2-normalized per-member vectors**
  (per-component mean across the `n_estimators` fires, then re-L2-normalize). This mirrors how the
  reference embedding benchmark (arXiv 2511.14276) aggregates *TabPFN* row embeddings — "aggregated into
  final row embeddings by taking the **average per component**" over multiple feature predictions. The
  paper does **not** specify any aggregation for TabICL (it only states the 512-d CLS source), so
  averaging is a defensible, not a prescribed, recipe — measure it against n_estimators=1 before adopting.
- **Avoid calling `clf.model_` directly** unless you specifically need to bypass the ensemble: you then
  must replicate `TransformToNumerical` (ordinal-encode categoricals) + the per-member normalization
  views yourself, and you couple harder to the private `_model` internals. The `fit/predict` + hook path
  applies the **official** preprocessing for free.
- **Preprocessing best practice (per-table, reproducible):** (1) go through `clf.fit(X_ctx, y_ctx)` /
  `clf.predict(X_q)` so the official `EnsembleGenerator` preprocessing runs; (2) `n_estimators=1`,
  fixed `random_state`; (3) **L2-normalize** the final 512-d vector for within-table cosine; (4) freeze
  the context set + seed because embeddings are **context-dependent and not cross-table comparable**;
  (5) chunk queries (the `InferenceManager` may itself chunk → the hook can fire multiple times per
  `predict`, so slice query rows by `[:, train_size:]` and reassemble — exactly the adapter's logic).

## Details

### Why members differ (and why averaging is non-trivial)
`predict()` runs `n_estimators` members built by `EnsembleGenerator`: each member permutes features and
applies a different normalization/preprocessing view. The 512-d row CLS is produced by
`RowInteraction._aggregate_embeddings` (last row block: `q=CLS tokens, k/v=full row`, `out_ln`,
`flatten(-2)` → `(B,T,C*E)=(B,T,512)`). Because the column embedding is target-aware and the per-member
view differs, the intermediate CLS vector is **not** identical across members even though the model's
final prediction is designed to be roughly permutation-robust. Hence:
- naive averaging mixes vectors from different normalization views → fine for a "smoothed" embedding,
  but each is a valid representation, not a noisy copy of one truth;
- average **after** L2-normalizing each member (so no single high-norm view dominates), then renormalize.

### Three options, ranked
1. **`n_estimators=1` (recommended canonical).** Deterministic, reproducible, single fixed view.
   Matches the adapter and the implicit field practice. Downside: the view is arbitrary.
2. **Average over members.** `clf = TabICLClassifier(n_estimators=K, random_state=0)`; collect all
   qualifying hook fires per row, L2-normalize each, mean, renormalize. More robust; bookkeeping needed
   to map fires→members/rows (members and the InferenceManager both chunk). Defensible by analogy to
   2511.14276's TabPFN aggregation; verify it actually helps your downstream task.
3. **Call `model_` directly.** Maximum control, no ensemble; must replicate `TransformToNumerical` +
   normalization and run `model_.eval()` on your own `(B,T,d)` tensor. Most private-API coupling. Use
   only if you need a single bespoke preprocessing.

### Reference benchmark context (arXiv 2511.14276)
- Confirms TabICL row embedding = **512-d**, extracted "from the first stage, where a set transformer
  processes columns independently ... via learnable [CLS] tokens" — i.e. our `row_interactor` hook point.
- For TabPFN it defines three task-agnostic schemes (TabPFNColumns = iterate-predict-each-feature then
  **average per component**; TabPFNConstant = artificial constant target; TabPFNRandom = artificial
  N(0,1) target). The "artificial target when no natural label exists" trick is directly applicable to
  TabICL extraction (our adapter uses a deterministic pseudo-label from a low-cardinality column — same
  idea).
- It does **not** publish a TabICL aggregation/preprocessing recipe → our hook + n_estimators=1 + L2
  recipe remains ours (grounded in the installed source).

## Open questions / to verify
- Empirically: does K-member averaging beat n_estimators=1 on any downstream signal we care about, or is
  it within noise? (Untested; the RAG retrieval channel is already locked OFF so test elsewhere, e.g. a
  within-table clustering/typicality probe.)
- Exact fire-count bookkeeping when **both** ensembling (K>1) and InferenceManager chunking are on —
  confirm the (member, chunk) → row mapping before trusting an average (n_estimators=1 sidesteps this).
- Whether `model_`-direct extraction with a single standardization materially differs from the
  EnsembleGenerator single-member output (would justify or kill option 3).

## Sources
- [arXiv 2511.14276 (HTML v2)](https://arxiv.org/html/2511.14276v2) — TabICL emb=512 from column-then-row CLS; TabPFN "average per component" aggregation + constant/random artificial-target schemes; no TabICL aggregation recipe given.
- [TabEmbedBench code](https://github.com/ContactSoftwareAI/TabEmbedBench) — the benchmark's extraction implementations (cross-reference for exact handling).
- Local `external/tabicl/src/tabicl/_model/interaction.py` — `RowInteraction._aggregate_embeddings` (the 512-d CLS).
- Local `external/tabicl/src/tabicl/_sklearn/classifier.py` — `EnsembleGenerator` (per-member feature shuffle + normalization views), `TransformToNumerical`.
- Local `rag/embed/tabicl_adapter.py` — working n_estimators=1 + hook + per-chunk query slicing + L2-normalize implementation.
</content>
