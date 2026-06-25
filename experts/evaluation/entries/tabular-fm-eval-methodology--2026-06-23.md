---
topic: Evaluation methodology for tabular foundation models and retrieval
expert: evaluation-expert
date: 2026-06-23
sources:
  - https://jmlr.org/papers/v7/demsar06a.html
  - https://jmlr.org/papers/v17/benavoli16a.html
  - https://arxiv.org/abs/2506.16791
  - https://arxiv.org/html/2407.00956v4
  - https://github.com/LAMDA-Tabular/TALENT
  - https://scikit-learn.org/stable/modules/model_evaluation.html
  - https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html
  - https://scikit-posthocs.readthedocs.io/en/latest/tutorial.html
  - https://sherbold.github.io/autorank/
  - https://www.pinecone.io/learn/offline-evaluation/
  - https://arxiv.org/abs/2407.02464
confidence: high
---

# Evaluation methodology for tabular foundation models and retrieval

## Key takeaways
- **Metric per task type (recommended for S8):**
  - **Binary classification → ROC-AUC** headline; add **PR-AUC** (a.k.a. average precision) when the
    positive class is rare, because ROC-AUC stays optimistically high under heavy imbalance.
  - **Multiclass → report two metrics, not one.** Use **balanced accuracy** (= macro-averaged recall) as
    the *interpretable* headline that directly exposes minority-class collapse, **plus log-loss** (a
    *strictly proper scoring rule*) as the calibration-aware companion. Optionally ROC-AUC one-vs-rest
    (macro) for a threshold-free discrimination view. This matches the field: **TabArena uses ROC-AUC for
    binary and log-loss for multiclass**; balanced accuracy adds human-readability and per-class insight.
  - **Always report per-class recall** (a class × dataset table / heatmap). Aggregate accuracy hides that
    a model can score well by abandoning minority and many-class targets — the exact failure S8 is asked to
    surface.
- **ROC-AUC is NOT a proper scoring rule** (it only ranks; it ignores calibration). **Log-loss and Brier
  score are proper** (minimized only when predicted probabilities match the true posterior). If S8 wants to
  say anything about probability quality, it must use a proper score, not AUC.
- **Statistical significance with a small set of datasets:**
  - **Two models** (released vs `step-3000`, or model A vs B): **Wilcoxon signed-rank test** over the
    per-dataset paired metric. This is the Demšar (2006) recommendation and the most robust choice.
  - **3+ models** (the S9 size sweep + released anchor): **Friedman test** for any difference, then a
    post-hoc + a **critical-difference (CD) diagram** (Demšar 2006).
  - **Pitfall (Benavoli 2016):** do **not** report the **Nemenyi mean-ranks** post-hoc as the verdict — its
    conclusion for a given pair *changes when you add/remove other models from the pool*, so it can be
    gamed/contradictory. Prefer **pairwise Wilcoxon signed-rank with Holm correction** for the post-hoc
    decisions; the CD diagram is fine as a *visual summary* but back the actual claims with Wilcoxon-Holm.
    TALENT does exactly this (Wilcoxon-Holm + CD diagrams).
  - **How many datasets:** non-parametric tests have low power with few datasets; ~10 is a common practical
    floor and Friedman/CD diagrams are only meaningful with enough datasets to rank. **S8's ~30+ datasets is
    a statistically solid base** for Wilcoxon and for a CD diagram over the size sweep. Never claim
    significance a tiny N cannot support; report effect sizes / win-loss-tie counts alongside p-values.
- **Accuracy-spread reporting (the S8 headline):** summarize the across-dataset distribution with
  **mean, std, min, median, IQR, and ranked per-dataset values**, and visualize with a **box/violin + strip
  plot** (one point per dataset) and a **ranked bar chart with bootstrap CIs**. Report the *distribution*,
  not just the mean.
- **RAG retrieval eval with ~30 queries (S5):** use a **percentile bootstrap over queries** (resample the 30
  per-query scores with replacement, 1,000–10,000 times, take 2.5/97.5 percentiles) for CIs on
  precision@k / nDCG@k / MRR; use a **paired bootstrap** when comparing two configs. **Be honest: 30 queries
  gives wide CIs** — enough to detect only large differences (the classic IR practical floor is ~50 TREC
  topics). This is consistent with S5's already-locked conclusion that the TabICL channel "washes out".

## Details

### Metric selection — rationale and sklearn handles
- **Balanced accuracy** = average of per-class recall; on balanced data it equals plain accuracy, and a
  trivial majority-class classifier drops to ~`1/n_classes`. `sklearn.metrics.balanced_accuracy_score`
  (`adjusted=True` rescales chance to 0). It is **threshold-dependent** (needs hard predictions).
- **Log-loss** `sklearn.metrics.log_loss` — proper, calibration-sensitive, needs predicted probabilities;
  punishes confident wrong predictions. **Lower is better** (so to aggregate as "higher-is-better" use the
  error and rescale, as TabArena does).
- **ROC-AUC** `roc_auc_score(..., multi_class="ovr", average="macro")` for multiclass OvR. Rank-only,
  threshold-free, insensitive to calibration; under heavy imbalance can look great while precision is poor →
  pair with **PR-AUC** (`average_precision_score`).
- **Per-class:** `classification_report` / `recall_score(average=None)` gives the per-class recall vector;
  build a `class × dataset` matrix and render as a heatmap to localize degradation (minority classes,
  many-class problems).
- Supporting note: proper-scoring-rule benchmarks for tabular FMs (e.g. ScoringBench, 2026) argue the field
  over-relies on accuracy/AUC and under-reports calibration — reinforcing the "balanced-acc + log-loss" pair.

### How TabArena reports (primary precedent for S8 aggregation)
- 51 manually-curated real datasets (binary + multiclass + regression).
- **Per-task metric:** ROC-AUC (binary), **log-loss (multiclass)**, RMSE (regression); converted to an
  *error* (e.g. `1 − AUROC`) before aggregation.
- **Elo rating** as the headline aggregate: pairwise-comparison rating, **1000 Elo calibrated to a default
  random-forest config**, a 400-Elo gap ≈ 10:1 (91%) win probability, **100 bootstrap rounds → 95% CIs**.
- **Normalized score:** linearly rescale per dataset so **best = 1, median = 0, clip negatives to 0**, then
  average across datasets.
- Also reports **average rank** and **harmonic-mean rank** (the latter rewards occasional excellence).
- Distinctive: **post-hoc ensembling across HP configs** (reports the model *class* peak, not a single run).
  Public living leaderboard at tabarena.ai; repo `autogluon/tabarena`.
- *For TabCL S8 (zero-shot, no tuning):* Elo/post-hoc-ensembling is overkill; **borrow the
  normalized-score + average-rank aggregation and the bootstrap-CI discipline**, and report balanced
  accuracy as the interpretable headline.

### How TALENT reports
- 300+ datasets (120 binary, 80 multiclass, 100 regression); primary metric **accuracy** (classification),
  RMSE (regression); secondary F1/AUC.
- **15 random seeds**, mean across seeds; 64/16/20 train/val/test; 100 Optuna trials/method (tuned setting,
  unlike our zero-shot S8).
- Aggregates: **average rank**, shifted geometric mean (SGM), PAMA ("prob. of achieving best accuracy"),
  average relative improvement.
- Significance: **Wilcoxon-Holm** + **critical-difference diagrams** + paired-t heatmaps.

### Tooling for CD diagrams / ranked stats (so the harness can implement)
- **`autorank`** (PyPI): runs the full Demšar pipeline — normality/variance check → Friedman → Nemenyi →
  builds the CD diagram and a generated report; one call `autorank(df)` where `df` has one column per model,
  one row per dataset.
- **`scikit-posthocs`**: `posthoc_nemenyi_friedman`, `posthoc_wilcoxon`, and `critical_difference_diagram()`
  for plotting from average ranks + a significance matrix. Pairs with `scipy.stats.wilcoxon` /
  `friedmanchisquare`. All local, no external API.

### Bootstrap CIs for retrieval metrics (S5)
- Standard recipe (Pinecone offline-eval guide; general IR practice): treat per-query scores as the sample,
  **resample queries with replacement** B≈1,000–10,000 times, recompute the mean each time, take the
  2.5/97.5 percentiles. For **A vs B**, bootstrap the **paired per-query difference** and check whether the
  CI excludes 0 (equivalent to a randomization/permutation test).
- The arxiv paper *Reliable Confidence Intervals for IR Evaluation* (2407.02464) targets the harder case of
  **LLM-generated relevance labels** (prediction-powered inference / conformal risk control to correct
  annotation bias). **TabCL does not need this** — S5 ground truth is *programmatic* from the canonicalized
  corpus, so plain percentile bootstrap is appropriate; cite it only as the reference for "what to do if
  labels were noisy/LLM-judged."

## Open questions / to verify
- For S8 multiclass: confirm whether to *aggregate* balanced accuracy by simple mean across datasets or by
  TabArena-style normalized score (per-dataset rescale). Recommend reporting **both** the raw mean/std/IQR
  spread (interpretable) and a normalized-score table (cross-dataset comparable).
- Exact CD-diagram inputs when models tie frequently on easy datasets (rank ties inflate; check `autorank`'s
  tie handling on our suite).
- Whether ~30 retrieval queries with the locked "TabICL washes out" effect size already gives a CI that
  excludes a meaningful lift — worth computing the paired-bootstrap CI explicitly when S5 is MLflow-logged.

## Sources
- [Demšar 2006, JMLR — Statistical Comparisons of Classifiers over Multiple Data Sets](https://jmlr.org/papers/v7/demsar06a.html) — canonical: Wilcoxon for 2, Friedman + post-hoc + CD diagrams for many.
- [Benavoli, Corani, Mangili 2016, JMLR — Should We Really Use Post-Hoc Tests Based on Mean-Ranks?](https://jmlr.org/papers/v17/benavoli16a.html) — why to avoid Nemenyi mean-ranks; prefer Wilcoxon/sign test (pool-independent).
- [TabArena: A Living Benchmark for ML on Tabular Data (arXiv 2506.16791)](https://arxiv.org/abs/2506.16791) — Elo + bootstrap CIs, normalized score (best=1/median=0/clip), per-task metrics (AUC/log-loss/RMSE).
- [A Closer Look at Deep Learning Methods on Tabular Datasets / TALENT (arXiv 2407.00956v4)](https://arxiv.org/html/2407.00956v4) — 300+ datasets, 15 seeds, average rank/SGM/PAMA, Wilcoxon-Holm + CD diagrams.
- [TALENT repo](https://github.com/LAMDA-Tabular/TALENT) — implementation of the above aggregation/metrics.
- [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html) — definitions of balanced accuracy, log-loss (proper), ROC-AUC, average precision.
- [sklearn balanced_accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html) — macro-recall; `adjusted=True` chance-correction.
- [scikit-posthocs tutorial](https://scikit-posthocs.readthedocs.io/en/latest/tutorial.html) — `posthoc_nemenyi_friedman`, `critical_difference_diagram()`.
- [autorank docs](https://sherbold.github.io/autorank/) — automated Friedman→Nemenyi→CD-diagram pipeline.
- [Pinecone — Evaluation Measures in Information Retrieval](https://www.pinecone.io/learn/offline-evaluation/) — precision@k/nDCG/MRR definitions and bootstrap CI practice.
- [Reliable Confidence Intervals for IR Evaluation (arXiv 2407.02464)](https://arxiv.org/abs/2407.02464) — bias-corrected CIs when labels are LLM-generated (reference only; not needed for programmatic GT).
