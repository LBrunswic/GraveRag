---
topic: "Zero-shot in-context accuracy-spread benchmark for TabICL on a real test-only suite (OpenML-CC18 / TabArena), per-dataset + per-class methodology"
expert: tabicl-expert
date: 2026-06-23
sources:
  - "OpenML-CC18 suite docs + curation criteria: https://docs.openml.org/benchmark/ and https://www.openml.org/api/v1/xml/study/OpenML-CC18 (Bischl et al. 2019, OpenML-CC18 / 'OpenML Benchmarking Suites', arXiv 1708.03731)"
  - "TabArena: A Living Benchmark for Machine Learning on Tabular Data — arXiv 2506.16791 / OpenReview jZqCqpCLdU (NeurIPS 2025 D&B spotlight); 51 curated datasets (38 clf + 13 reg) filtered from 1053"
  - "tabicl 2.1.1 source: TabICLClassifier.fit docstring/body (site-packages/tabicl) — primary evidence of no-gradient in-context fit"
  - "TabICLv2 paper arXiv 2602.11139; repo github.com/soda-inria/tabicl"
  - "Env: conda tabcl, tabicl 2.1.1, openml 0.15.1, sklearn 1.9.0, torch 2.12.1, matplotlib 3.11.0; node1 RTX 4090 24GB"
confidence: high
---

# Zero-shot in-context accuracy-spread benchmark — protocol, suite, methodology

## 1. Zero-shot / no-finetune protocol for TabICL (verified from source)

`TabICLClassifier.fit(X, y)` does **NO gradient training**. Its docstring states verbatim:
*"The model itself is not trained on the data; it uses in-context learning at inference time."*
The body only: (1) `LabelEncoder` on `y`, (2) `TransformToNumerical` on `X`, (3) fits an
`EnsembleGenerator` (feature/class shuffles + normalization views, `n_estimators` members),
(4) `_load_model()` loads the pretrained checkpoint, (5) optional KV-cache precompute. There is
**no optimizer, no `loss.backward()`, no `.train()` step**. Prediction runs forward passes over the
[support ⊕ query] sequence; the support set (what sklearn calls the "training" set) is the **sole
conditioning signal**. This is genuine zero-shot in-context learning: every real dataset is held-out
because the released weights were pretrained only on synthetic priors.

**How to ASSERT no gradient update per dataset (harness-level):**
- Snapshot a checksum/hash of `clf.model_.state_dict()` (or a few param tensors) **before** `fit` and
  **after** `predict`; assert byte-identical → proves weights never changed.
- Assert the model carries no optimizer and is used under inference (TabICL predicts under
  `torch.inference_mode`/`no_grad` internally). The state-dict-hash equality is the strongest,
  model-agnostic check and is what our harness logs (`weights_unchanged=True`).

**Support/query split.** TabICL's `fit` = "load the support context"; `predict` = "answer queries".
So a standard stratified train/test split *is* the support/query split: `Xtr,ytr` → support context,
`Xte` → query set. No CV refit needed; repeat over seeds for spread. Keep the support set within the
model's effective context (released v2 trained ≤ a few k rows; subsample support to ~≤4–5k for speed
and to stay in-distribution).

## 2. Suite: OpenML-CC18 (primary pool) — composition + licensing

OpenML-CC18 = **72 classification datasets**, curated (Bischl et al. 2019) with criteria that make it
ideal for a "real, non-artificial, test-only" suite:
- classification only; **≥2 classes, each class ≥20 obs, minority/majority class ratio > 5%**
  (so nothing is pathologically degenerate, but imbalance up to ~20:1 is allowed);
- **500–100,000 observations**; **< 5000 features after one-hot**;
- **no artificial datasets**; no subsets/binarizations of other datasets;
- **not trivially predictable** (single feature or a simple tree must not solve it);
- source/reference available.
- **License:** the suite is published under **CC-BY**; individual datasets carry their own OpenML
  `licence` metadata (mostly Public Domain / CC0 / CC-BY, many UCI-origin). Record the per-dataset
  `licence` field programmatically — it is the source of truth for the manifest (do not hand-assert).

Access: `openml.study.get_suite("OpenML-CC18")` → `.data` is the list of dataset ids;
`openml.datasets.get_dataset(id, download_data=False)` gives qualities
(`NumberOfInstances/Features/Classes`, `MajorityClassPercentage`, `MinorityClassPercentage`) and
`.licence` / `.citation` without downloading the data (metadata is light, laptop-side OK).

**TabArena** (arXiv 2506.16791, NeurIPS 2025 D&B): 51 manually-curated real-world datasets (38 clf +
13 reg) filtered from 1053 (removed 491 duplicates, 135 image-derived, etc.). Stronger "real-world"
curation than CC18 but the clf subset overlaps OpenML and several need the `tabarena`/`tabrepo`
package + HF/Kaggle fetch. For Sprint 8 we use **OpenML-CC18 as the pool** (pure OpenML fetch, fully
offline-cacheable, CC-BY) and note CC18↔TabArena lineage; TabArena is the upgrade path.

## 3. Curating for accuracy SPREAD across the target distribution

Goal: pick ~30+ datasets so the **target distribution genuinely varies** along two axes:
- **#classes:** binary, low-multiclass (3–7), and many-class (10–26+, e.g. letter=26, mfeat=10).
- **class balance:** near-balanced (≈uniform) → imbalanced (minority/majority small). CC18's
  `MinorityClassPercentage` / `MajorityClassPercentage` qualities quantify this; define
  `imbalance_ratio = majority% / minority%` (1.0 = perfectly balanced for binary).
Stratify the pick across the (#classes × imbalance) grid rather than just taking the first N.

## 4. Scoring methodology — per-dataset + per-class

- **Per-dataset primary metric (matches the repro + paper framing):**
  - binary → **ROC-AUC** (`roc_auc_score(yte, proba[:,1])`), threshold-free, robust to imbalance;
  - multiclass → **balanced accuracy** (`balanced_accuracy_score` = macro-avg recall), which weights
    every class equally so minority-class collapse is visible. Also log macro ROC-AUC (OVR) for color.
  - Also always log plain accuracy for reference.
- **Per-class metric:** **per-class recall** (a.k.a. per-class accuracy = TP/support) from the
  confusion matrix / `classification_report`. This is the "where does it degrade" signal — minority
  classes and many-class problems are where recall craters even when overall accuracy looks fine.
- **Spread analysis:** across datasets report **mean / std / min / max / IQR** of the primary metric,
  ranked; within datasets report the spread of per-class recall (min class recall, gap = max−min).
  Headline question: does the released model's per-class recall collapse on minority / many-class?

## 5. Practical / compute notes

- Heavy load = ~30 datasets × N models × S seeds → run **detached on node1** (`nohup … & .done/.failed`
  marker), poll the log. Keep subsample caps tight (this × the S9 size sweep is the budget).
- Per dataset×model×seed run = one **MLflow** run (experiment `tabcl-spread-bench`); log
  per-dataset metrics + per-class recalls + `weights_unchanged` + timing as params/metrics.
- Our `step-3000` small model (`max_classes` from its config; embed_dim 64) can be fed via
  `serve/tabicl_predict.py` with a checkpoint path override — same sklearn fit/predict path as
  released, so the harness is model-agnostic.
- Gotcha: a few CC18 datasets have many classes (letter 26, etc.) → TabICL needs
  `support_many_classes=True` when `n_classes > model.max_classes` (released v2 max_classes is 10);
  otherwise `fit` raises. Either enable it or cap the suite's max #classes per the chosen design.

## Open questions / next
- Confirm released v2 `max_classes` (=10 expected) and whether many-class ensembling materially slows
  letter/26-class; decide cap vs. enable `support_many_classes`.
- Does `step-3000` (small, `col_feature_group=False`) handle multiclass>its trained max gracefully?
- Upgrade pool to the true TabArena 38-clf list (needs `tabarena`/`tabrepo` install) for a stronger,
  more "real-world" curation in a later pass.
