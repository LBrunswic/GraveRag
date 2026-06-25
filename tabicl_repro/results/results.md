# TabICLv2 benchmark reproduction (subset)

Empirical check of the TabICLv2 headline claim (arXiv **2602.11139**): the *released* TabICLv2 weights, used **with no per-dataset tuning**, match or beat strong tabular baselines and rank best on average across standard benchmarks (TabArena / TALENT, whose datasets come from OpenML). This is a **SUBSET** (8 OpenML datasets, subsampled) run on a single RTX 4090 Laptop GPU — a directional confirmation, **not** the full benchmark.

## Run configuration

- Date: 2026-06-22 21:28:43  |  device: `cuda`  |  seed: 0
- Subsample cap: 6000 rows  |  test_size: 0.3  (stratified for classification)
- tabicl 2.1.1 (released v2 weights, defaults: n_estimators=8), sklearn 1.9.0, torch 2.12.1+cu130
- Total wall-clock: **48 s**

## Per-dataset results

### Classification (primary metric: ROC-AUC binary / balanced-acc multiclass)

| dataset | n_used (train/test) | classes | model | accuracy | balanced_acc | ROC-AUC | time (s) |
|---|---|---|---|---|---|---|---|
| credit-g | 1000 (700/300) | 2 | HistGradBoost | 0.7767 | 0.7040 | 0.8146 | 0.21 |
| credit-g | 1000 (700/300) | 2 | RandomForest | 0.7767 | 0.6722 | 0.8281 | 0.26 |
| credit-g | 1000 (700/300) | 2 | TabICLv2 | 0.7933 | 0.7000 | 0.8275 | 1.15 |
| phoneme | 5404 (3782/1622) | 2 | HistGradBoost | 0.8859 | 0.8622 | 0.9472 | 0.26 |
| phoneme | 5404 (3782/1622) | 2 | RandomForest | 0.8964 | 0.8702 | 0.9549 | 0.23 |
| phoneme | 5404 (3782/1622) | 2 | TabICLv2 | 0.9131 | 0.8967 | 0.9712 | 1.2 |
| qsar-biodeg | 1055 (738/317) | 2 | HistGradBoost | 0.8707 | 0.8474 | 0.9181 | 0.24 |
| qsar-biodeg | 1055 (738/317) | 2 | RandomForest | 0.8549 | 0.8286 | 0.9279 | 0.2 |
| qsar-biodeg | 1055 (738/317) | 2 | TabICLv2 | 0.8738 | 0.8543 | 0.9391 | 1.34 |
| jannis | 6000 (4200/1800) | 4 | HistGradBoost | 0.6856 | 0.5117 | 0.8461 | 1.03 |
| jannis | 6000 (4200/1800) | 4 | RandomForest | 0.6906 | 0.4982 | 0.8311 | 0.29 |
| jannis | 6000 (4200/1800) | 4 | TabICLv2 | 0.7283 | 0.5469 | 0.8833 | 6.01 |

### Regression (primary metric: R²)

| dataset | n_used (train/test) | model | R² | RMSE | time (s) |
|---|---|---|---|---|---|
| cpu_act | 6000 (4200/1800) | HistGradBoost | 0.9839 | 2.22 | 0.21 |
| cpu_act | 6000 (4200/1800) | RandomForest | 0.9806 | 2.43 | 0.22 |
| cpu_act | 6000 (4200/1800) | TabICLv2 | 0.9862 | 2.05 | 1.95 |
| houses | 6000 (4200/1800) | HistGradBoost | 0.8106 | 51282.19 | 0.19 |
| houses | 6000 (4200/1800) | RandomForest | 0.7829 | 54901.28 | 0.15 |
| houses | 6000 (4200/1800) | TabICLv2 | 0.8529 | 45189.69 | 1.37 |
| wine_quality | 6000 (4200/1800) | HistGradBoost | 0.4422 | 0.63 | 0.19 |
| wine_quality | 6000 (4200/1800) | RandomForest | 0.4872 | 0.61 | 0.15 |
| wine_quality | 6000 (4200/1800) | TabICLv2 | 0.5445 | 0.57 | 1.35 |
| abalone | 4177 (2923/1254) | HistGradBoost | 0.5358 | 2.21 | 0.23 |
| abalone | 4177 (2923/1254) | RandomForest | 0.5413 | 2.20 | 0.13 |
| abalone | 4177 (2923/1254) | TabICLv2 | 0.5995 | 2.05 | 1.25 |

## Per-dataset ranks (1 = best, by primary metric)

| dataset | HistGradBoost | RandomForest | TabICLv2 |
|---|---|---|---|
| credit-g | 3.0 | 1.0 | 2.0 |
| phoneme | 3.0 | 2.0 | 1.0 |
| qsar-biodeg | 3.0 | 2.0 | 1.0 |
| jannis | 2.0 | 3.0 | 1.0 |
| cpu_act | 2.0 | 3.0 | 1.0 |
| houses | 2.0 | 3.0 | 1.0 |
| wine_quality | 3.0 | 2.0 | 1.0 |
| abalone | 3.0 | 2.0 | 1.0 |

## Average-rank summary (lower is better)

| model | average rank | wins (rank-1 datasets) |
|---|---|---|
| TabICLv2 | 1.125 | 7 |
| RandomForest | 2.250 | 1 |
| HistGradBoost | 2.625 | 0 |

## Comparison to the paper's claim

On this subset, **TabICLv2 achieved the best average rank (1.125)** across the 8 datasets, using the released weights with **no tuning**. This is consistent with the paper's headline result (arXiv 2602.11139), which reports that out-of-the-box TabICLv2 tops the full TabArena and TALENT leaderboards on average rank, beating strong baselines including RealTabPFN-2.5 and gradient-boosted trees.


TabICLv2 was **not** strictly best on: credit-g (see the rank table above).


**Caveats.** (1) This is a small SUBSET (8 datasets, subsampled to ≤6000 rows), not the full TabArena/TALENT benchmark, so ranks are indicative only. (2) Baselines are sklearn defaults (HistGradientBoosting and RandomForest), not tuned AutoGluon/CatBoost ensembles or RealTabPFN-2.5, so this is a weaker bar than the paper's. (3) A single seeded split per dataset (no CV) is used for speed. The goal is to confirm the *direction* of the claim cheaply, which it does.
