---
topic: "Reproducing the TabICLv2 headline benchmark claim on a small OpenML subset (released weights, no tuning)"
expert: tabicl-expert
date: 2026-06-22
sources:
  - "Sprint work item; code + results: /home/maxbrain/TabCL/experts/tabicl_repro/"
  - "arXiv 2602.11139 — TabICLv2 (headline: tops TabArena & TALENT on avg rank, beats RealTabPFN-2.5)"
  - "Env: conda tabcl, tabicl 2.1.1, sklearn 1.9.0, torch 2.12.1+cu130, RTX 4090 Laptop 16GB"
  - "openml 0.15.1 (pip-installed into tabcl); datasets via sklearn.datasets.fetch_openml(data_id=...)"
confidence: high
---

# Benchmark reproduction on a small subset — result + recipe

## Key takeaways

- **Claim confirmed (directionally).** Released TabICLv2 weights, defaults, NO tuning, on 8
  small/medium OpenML datasets (4 classification + 4 regression): **best average rank 1.125**
  vs RandomForest 2.250 and HistGradientBoosting 2.625. TabICLv2 ranked #1 on **7/8** datasets.
  Only loss: `credit-g` binary ROC-AUC 0.8275 vs RandomForest 0.8281 (a hair; TabICLv2 still had
  higher accuracy 0.793 there). This matches the paper's framing (avg rank, TabICLv2 on top).
- **Total runtime ≈ 48 s** for all 8 datasets × 3 models on the 4090 (first run incl. OpenML
  downloads + regressor-ckpt download). TabICL per-dataset: ~1.2–2 s (classification/regression
  at ≤6000 rows); jannis multiclass(4) at 6000 rows was the slowest at ~6 s. sklearn baselines
  <0.3 s each. Inference is GPU-fast; the only real wait is first-time dataset/ckpt download.
- **Regressor checkpoint** `tabicl-regressor-v2-20260212.ckpt` was NOT cached initially — first
  `TabICLRegressor().fit` auto-downloads it from HF `jingang/TabICL` (classifier ckpt was already
  cached). Both default `checkpoint_version` names are dated `-v2-20260212`.

## Recipe / decisions that worked (reuse these)

- **Dataset selection (stable OpenML data_ids, all in CC18/AMLB/TabArena/TALENT lineage):**
  clf — credit-g(31, binary+categoricals), phoneme(1489, binary), qsar-biodeg(1494, binary 41f),
  jannis(41168, multiclass-4); reg — cpu_act(197), houses(537, california), wine_quality(287),
  abalone(44956). Probe metadata cheaply with
  `openml.datasets.get_dataset(id, download_data=False, download_qualities=True)` (no full download)
  to confirm n / #features / #classes / target before committing.
- **Subsample cap = 6000 total rows** before a single stratified 70/30 split → ≤4200 train
  (keeps train ≤5000, fits 16GB, fast). One seeded split (random_state=0), no CV, for speed.
- **Shared preprocessing for fairness:** ordinal-encode object/category/bool feature cols,
  median-impute NaNs, LabelEncode classification targets. Needed because **RandomForest cannot
  ingest strings or NaNs**; HGB and TabICL can, but a shared numeric matrix keeps it apples-to-apples
  (TabICL still applies its own normalization internally).
- **Ranking metric (paper framing):** higher-is-better primary per dataset — ROC-AUC (binary),
  balanced-accuracy (multiclass), R² (regression); average ranks across datasets, lowest wins.
- **Defaults used:** `TabICL*(device="cuda", random_state=0)` → `n_estimators=8`, `use_amp="auto"`;
  sklearn estimators at defaults (`random_state=0`, RF `n_jobs=-1`).

## Gotchas

- `import tabicl; tabicl.__version__` raises (custom `__getattr__`); use
  `importlib.metadata.version("tabicl")`. Public API is only
  `TabICLClassifier, TabICLRegressor, InferenceConfig`.
- `fetch_openml(as_frame=True)` returns pandas `category`/`object`/`bool` dtypes — detect & encode;
  some columns can be all-NaN (drop them first).
- This is explicitly a **weaker bar than the paper**: baselines are sklearn defaults, not tuned
  AutoGluon/CatBoost or RealTabPFN-2.5, and it's a subset. Clearing it confirms direction only.

## Open questions / next

- Scale to the actual TabArena/TALENT curated suites if the `tabarena` pip package installs cleanly
  (not attempted — known OpenML ids sufficed). Add tuned/ensemble baselines + CV for a stronger bar.
- Row-embedding extraction hook (RowInteraction CLS) is NOT needed for benchmark repro; it is the
  Sprint-4 RAG adapter. Noted, not built here.
