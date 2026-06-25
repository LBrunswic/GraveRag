---
topic: Is TabICLUnsupervised (score_samples / impute / generate) a useful exploratory signal (anomaly / data-quality / per-table novelty)? NOT a retrieval-channel revival.
expert: tabicl-expert
date: 2026-06-23
sources:
  - "Local: site-packages/tabicl/_unsupervised/unsupervised.py (TabICLUnsupervised: fit/score_samples/impute/generate)"
  - https://arxiv.org/html/2511.14276v2
  - "Project: eval/results/metrics.{md,json} — S5 LOCKED the RAG TabICL retrieval channel OFF (washes out / slightly negative)"
confidence: medium
---
# TabICLUnsupervised as an exploratory signal (not a retrieval channel)

## Key takeaways
- **Framing (locked context):** the RAG **TabICL retrieval channel was measured in S5 and locked OFF**
  (washes out / slightly negative; fusion weight ≈ 0). So `TabICLUnsupervised` is **not** a way to
  revive that channel. Evaluate it only as an *exploratory* per-table tool: **anomaly/outlier scoring,
  data-quality/QA flags, missing-cell imputation, per-table novelty** — never as a global cross-table
  retrieval signal (its density, like its embeddings, is context/table-dependent).
- **API (confirmed from the installed 2.1.1 source).** `from tabicl import TabICLUnsupervised` works via
  the package `__getattr__` (it is not in the top-level `dir()` but is importable). Methods:
  - `fit(X, y=None)` — stores `X` as conditioning context, auto-detects categoricals
    (`max_categories=10`), loads shared weights once.
  - `score_samples(X, n_permutations=4)` → **outlier/density** score; chain-rule log-prob averaged over
    K feature orderings. **Higher = more normal, lower = outlier.** This is the data-quality signal.
  - `impute(X, temperature=1e-8, n_iterations=2)` — fill NaNs by conditioning on other columns
    (numerical via quantile ICDF; categorical via predictive dist). Directly relevant to our finance
    corpus (5–15% missing by design).
  - `generate(n_samples=100, temperature=1.0)` — autoregressive synthetic rows (least relevant to RAG).
  - Defaults `n_estimators=8`, `random_state=42`, `device` auto.
- **Temper expectations on the anomaly angle.** The independent embedding benchmark (arXiv 2511.14276)
  ran TabICL/TabPFN representations on **ADBench outlier detection** and found them **beaten by, or
  statistically indistinguishable from, cheap `TableVectorizer`+sphere baselines**. That used the
  *embeddings*, not `TabICLUnsupervised`'s direct chain-rule density — which is a different, more
  purpose-built estimator — so `score_samples` is still worth an exploratory probe, but do not assume it
  will beat a simple baseline (e.g. IsolationForest / TableVectorizer) without measuring.
- **Recommendation:** treat `TabICLUnsupervised` as **optional, exploratory, default-OFF tooling**, not a
  fusion/retrieval channel. The two concrete, measurable use-cases worth a small spike (off the S8/S9
  critical path): (1) **`impute`** to fill missing finance cells before serialization/indexing (compare
  recall of filtered queries with vs without); (2) **`score_samples`** to rank rows by typicality and
  surface a "data-quality / review" flag (compare against IsolationForest as the cheap baseline). Anything
  wired into retrieval must be A/B-measured exactly like the S5 ablation.

## Details

### How it works
Decomposes `P(X) = P(x_1)·P(x_2|x_1)·…·P(x_d|x_<d)` via the chain rule; each conditional is a TabICL
classifier (categorical col) or regressor (numerical col), averaged over K random feature orderings to
reduce ordering dependence. `score_samples` exponentiates the mean per-feature log-prob; numerical
conditionals use the quantile-based ICDF `log_prob`, categorical use the predicted class probability.

### Cost / caveats
- **Expensive:** it runs one TabICL conditional **per feature × n_permutations × n_estimators**. For a
  wide finance table (≈17 numeric + 17 categorical candidate features) and many rows this is far heavier
  than a single classifier forward. Keep it **per-table**, cap the context (`fit` on a frozen ≤~1–2k-row
  sample), keep `n_permutations` small (4 default), and run on `node1`.
- **Context/table-dependent:** the density is conditioned on the `fit` context → scores are only
  meaningful **within one table** (same constraint as the embeddings). No cross-table comparison.
- **Categorical detection:** `max_categories=10` auto-detects categoricals; pass `categorical_features`
  explicitly for our known schema to avoid mis-typing numeric IDs.

### Why this is *not* the retrieval channel
S5's `iv−iii` ablation showed adding the TabICL retrieval channel changed P@10 −0.020 / nDCG −0.011 /
MRR +0.021 — i.e. it washes out; structured pre-filters are the dominant precision lever. A density score
does not address that null result; it answers a *different* question (is this row typical / is this cell
fillable?), which is why it is framed as data-quality/imputation tooling rather than a retrieval revival.

## Open questions / to verify
- Does `impute` measurably improve downstream retrieval recall on the queries that filter on currently-
  missing fields (the only place it could move a metric)? Needs a small A/B.
- Does `score_samples` beat IsolationForest/TableVectorizer as a per-table data-quality flag on our
  corpus, given 2511.14276's negative ADBench result for TabICL *embeddings*? Untested for the *density*.
- Wall-clock of `score_samples`/`impute` on `node1` for our widest tables — is it cheap enough to be
  worth a spike at all? Likely heavy.

## Sources
- Local `site-packages/tabicl/_unsupervised/unsupervised.py` — `TabICLUnsupervised` docstrings + signatures (`fit`, `score_samples(n_permutations=4)`, `impute(temperature, n_iterations)`, `generate(temperature)`); chain-rule density, higher=normal.
- [arXiv 2511.14276 (HTML v2)](https://arxiv.org/html/2511.14276v2) — TabICL/TabPFN embeddings on ADBench outlier detection are beaten by / indistinguishable from TableVectorizer+sphere (caution for the anomaly use-case).
- Project `eval/results/metrics.md` — S5 locked the TabICL **retrieval** channel OFF (washes out) → this signal is exploratory, not a channel revival.
</content>
