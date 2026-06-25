# TabICL zero-shot accuracy-spread benchmark (Sprint 8)

Real, **test-only**, **zero-shot / no-finetune** evaluation of TabICL on a license-documented OpenML-CC18 subset that deliberately spans the target distribution (#classes 2–26, class imbalance 1.0–18.6:1). TabICL conditions on the in-context **support set only** — every run verifies **no weight changed** with a **3-moment statistical checksum** (per parameter tensor: sum, sum-of-squares, and element count, all in float64, hashed together — `param_checksum`), computed **after fit** and **after predict**. The **first run's after-fit hash** seeds the cross-run baseline, so every subsequent run confirms **after-fit == after-predict AND the after-fit hash is constant across all runs** (`weights_unchanged`) — i.e. **zero gradient updates per dataset** (216/216 runs). This is a statistical-moment hash, *not* a byte-for-byte tensor comparison, but it is value-sensitive enough to flag any weight update.

## Run configuration

- Date: 2026-06-23 01:14:16  |  device: `cuda`  |  seeds: [0, 1, 2]  |  n_estimators: 8
- Datasets: 36  |  models: released, step-3000  |  total runs: 216
- tabicl 2.1.1, torch 2.12.1+cu130; weights_unchanged on **all** runs: **True**
- Total wall-clock: **162 s**

## Spread summary (per model, across datasets)

| model | n | mean | std | min | Q1 | median | Q3 | max | IQR | worst dataset | mean min-class recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| released | 36 | 0.869 | 0.164 | 0.224 | 0.836 | 0.910 | 0.975 | 0.999 | 0.139 | analcatdata_dmft (0.224) | 0.665 |
| step-3000 | 36 | 0.626 | 0.242 | 0.192 | 0.394 | 0.685 | 0.836 | 0.983 | 0.442 | analcatdata_dmft (0.192) | 0.256 |

> **De-mix the headline — the single "0.869" averages two different chance baselines and is *not* cleanly interpretable as a magnitude.** It blends **ROC-AUC** (17 binary datasets, chance 0.5) with **balanced accuracy** (19 multiclass datasets, chance 1/C) — two scales that must be read separately. De-mixed headline (per model, seeds averaged first, then across datasets):

| task slice | n | metric (chance) | released | step-3000 |
|---|---|---|---|---|
| binary | 17 | ROC-AUC (0.5) | **0.895** | 0.848 |
| multiclass | 19 | balanced-acc (1/C) | **0.845** | 0.428 |
| all 36 | 36 | adjusted balanced-acc (chance-corrected, 0=chance/1=perfect) | **0.681** | 0.350 |

The de-mix shows the released≫step-3000 gap is **almost entirely multiclass** (binary paired Δ +0.047 vs multiclass paired Δ +0.417); the adjusted-balanced-accuracy row is the chance-corrected cross-task aggregate. Full paired significance, CIs and W/T/L are in the Statistical-backbone section below.

![spread](spread_benchmark.png)

## Per-dataset results (mean over seeds)

| dataset | classes | imb | metric | released primary | step-3000 primary | released min-recall | step-3000 min-recall |
|---|---|---|---|---|---|---|---|
| analcatdata_dmft | 6 | 1.26 | balanced_accuracy | 0.224 | 0.192 | 0.051 | 0.000 |
| connect-4 | 3 | 6.9 | balanced_accuracy | 0.494 | 0.350 | 0.000 | 0.000 |
| cmc | 3 | 1.89 | balanced_accuracy | 0.517 | 0.409 | 0.365 | 0.004 |
| eucalyptus | 5 | 2.04 | balanced_accuracy | 0.670 | 0.391 | 0.531 | 0.006 |
| jm1 | 2 | 4.17 | roc_auc | 0.741 | 0.722 | 0.133 | 0.157 |
| blood-transfusion-service-center | 2 | 3.2 | roc_auc | 0.749 | 0.728 | 0.303 | 0.041 |
| credit-g | 2 | 2.33 | roc_auc | 0.790 | 0.746 | 0.402 | 0.449 |
| kc1 | 2 | 5.47 | roc_auc | 0.833 | 0.788 | 0.229 | 0.257 |
| diabetes | 2 | 1.87 | roc_auc | 0.835 | 0.832 | 0.562 | 0.642 |
| steel-plates-fault | 7 | 12.23 | balanced_accuracy | 0.836 | 0.310 | 0.599 | 0.000 |
| electricity | 2 | 1.36 | roc_auc | 0.868 | 0.781 | 0.715 | 0.667 |
| vehicle | 4 | 1.1 | balanced_accuracy | 0.870 | 0.542 | 0.732 | 0.259 |
| pc1 | 2 | 13.4 | roc_auc | 0.874 | 0.745 | 0.256 | 0.000 |
| satimage | 6 | 2.45 | balanced_accuracy | 0.886 | 0.626 | 0.598 | 0.016 |
| churn | 2 | 6.07 | roc_auc | 0.889 | 0.824 | 0.660 | 0.356 |
| mfeat-fourier | 10 | 1.0 | balanced_accuracy | 0.892 | 0.401 | 0.640 | 0.000 |
| letter | 26 | 1.11 | balanced_accuracy | 0.892 | 0.196 | 0.760 | 0.000 |
| adult | 2 | 3.18 | roc_auc | 0.902 | 0.863 | 0.592 | 0.536 |
| bank-marketing | 2 | 7.55 | roc_auc | 0.919 | 0.848 | 0.419 | 0.296 |
| qsar-biodeg | 2 | 1.96 | roc_auc | 0.928 | 0.891 | 0.758 | 0.670 |
| phoneme | 2 | 2.41 | roc_auc | 0.944 | 0.856 | 0.751 | 0.665 |
| climate-model-simulation-crashes | 2 | 10.74 | roc_auc | 0.960 | 0.961 | 0.696 | 0.710 |
| car | 4 | 18.61 | balanced_accuracy | 0.960 | 0.395 | 0.902 | 0.000 |
| splice | 3 | 2.16 | balanced_accuracy | 0.960 | 0.628 | 0.950 | 0.097 |
| wall-robot-navigation | 4 | 6.72 | balanced_accuracy | 0.962 | 0.452 | 0.922 | 0.000 |
| balance-scale | 3 | 5.88 | balanced_accuracy | 0.966 | 0.649 | 0.935 | 0.000 |
| vowel | 11 | 1.0 | balanced_accuracy | 0.974 | 0.310 | 0.874 | 0.000 |
| segment | 7 | 1.0 | balanced_accuracy | 0.976 | 0.744 | 0.930 | 0.473 |
| spambase | 2 | 1.54 | roc_auc | 0.989 | 0.968 | 0.918 | 0.892 |
| optdigits | 10 | 1.03 | balanced_accuracy | 0.990 | 0.352 | 0.966 | 0.000 |
| pendigits | 10 | 1.08 | balanced_accuracy | 0.993 | 0.460 | 0.976 | 0.000 |
| wdbc | 2 | 1.68 | roc_auc | 0.995 | 0.983 | 0.959 | 0.909 |
| wilt | 2 | 17.54 | roc_auc | 0.997 | 0.945 | 0.883 | 0.259 |
| MiceProtein | 8 | 1.43 | balanced_accuracy | 0.999 | 0.361 | 0.991 | 0.000 |
| kr-vs-kp | 2 | 1.09 | roc_auc | 0.999 | 0.938 | 0.986 | 0.839 |
| texture | 11 | 1.0 | balanced_accuracy | 0.999 | 0.366 | 0.993 | 0.000 |

## Statistical backbone (Sprint 10.3)

Recomputed **offline from the existing 216 per-run artifacts** — no re-eval. Unit = the **36 seed-averaged per-dataset scores** (seeds [0,1,2] averaged first); bootstrap = 10,000 resamples, RNG seed 0; α = 0.05. Numbers in `significance_stats.json` (`S8_*`).

### Released vs step-3000 — paired significance + per-model CIs (mixed primary)

| model | mean primary | bootstrap 95% CI |
|---|---|---|
| released | 0.869 | [0.809, 0.918] |
| step-3000 | 0.626 | [0.547, 0.706] |

- **Paired Wilcoxon** (released − step-3000, 36 datasets): Δ = **+0.242**, paired bootstrap 95% CI **[+0.168, +0.322]**, **p = 5.8e-11**, **win/tie/loss = 35/0/1**. **Released ≫ step-3000 is significant and the gap CI excludes 0 by a wide margin.** (The mixed-primary mean is reported for continuity with the spread table but it averages two different scales — see the de-mix below, which is the honest comparison.)

### DE-MIXED spread — binary ROC-AUC vs multiclass balanced-accuracy (different chance baselines)

The headline "primary" mixes **ROC-AUC (binary, chance 0.5)** with **balanced accuracy (multiclass, chance 1/n_classes)** — never average them directly. Split:

| task slice | n | metric (chance) | released | step-3000 | paired Δ (95% CI) | Wilcoxon p | W/T/L |
|---|---|---|---|---|---|---|---|
| binary | 17 | ROC-AUC (0.5) | 0.895 [0.855, 0.932] | 0.848 [0.808, 0.890] | **+0.047** [+0.032, +0.064] | 3.1e-5 | 16/0/1 |
| multiclass | 19 | balanced-acc (1/C) | 0.845 [0.744, 0.929] | 0.428 [0.365, 0.495] | **+0.417** [+0.325, +0.507] | 3.8e-6 | 19/0/0 |

**Key insight the mixed mean hid:** the released≫step-3000 gap is **almost entirely a multiclass story**. On binary AUC the under-trained model is only **−0.047** behind (already a strong ranker). On multiclass balanced accuracy it **collapses to 0.428** (barely above chance for the many-class datasets) vs released 0.845 — a **+0.417** gap, significant on **all 19/19** datasets. Reporting a single 0.626 "spread mean" for step-3000 masks a competent binary ranker bolted to a multiclass collapse.

### Cross-task aggregate — adjusted balanced accuracy (chance-corrected, comparable across tasks)

For any aggregate that mixes binary + multiclass, use **adjusted balanced accuracy** = (bacc − 1/C)/(1 − 1/C) (0 = chance, 1 = perfect) so every task shares a 0-chance baseline:

| model | adj. balanced-acc (all 36) | bootstrap 95% CI |
|---|---|---|
| released | 0.681 | [0.581, 0.775] |
| step-3000 | 0.350 | [0.280, 0.423] |

Paired Δ = **+0.331** [+0.248, +0.419], Wilcoxon **p = 9.6e-10**. The chance-corrected aggregate confirms the gap without the AUC/balanced-acc scale mismatch.

> **log-loss not available.** The runs store `roc_auc` / `balanced_accuracy` / per-class recall but **no predicted probabilities**, so a proper scoring rule (log-loss / Brier) cannot be computed retroactively. Recommend persisting `predict_proba` in the harness so the next run can report log-loss (TabArena's multiclass metric).

### Minority-collapse — two SEPARATE correlations (Spearman, 36 datasets)

`min-class recall` vs **imbalance ratio** and vs **#classes**, reported separately (they are different mechanisms, and they are confounded in this observational suite):

| model | Spearman(imbalance, min-recall) | Spearman(#classes, min-recall) |
|---|---|---|
| released | ρ = **−0.42**, p = 0.011 | ρ = +0.35, p = 0.036 |
| step-3000 | ρ = +0.01, p = 0.95 | ρ = **−0.75**, p < 1e-4 |

**Interpretation.** The two models fail for **different reasons**: the **released** model's minority collapse tracks **class imbalance** (ρ = −0.42, more imbalance → lower minority recall) and is *not* driven by #classes (the +0.35 is weak and confounded — the suite's many-class sets, e.g. texture/pendigits, are intrinsically easy). The **under-trained step-3000** is the opposite: imbalance is uncorrelated (ρ ≈ 0) but **#classes drives the collapse hard** (ρ = −0.75, p < 1e-4) — it abandons minority classes as the problem becomes more multiclass, exactly matching the multiclass-balanced-acc collapse above. These are observational correlations on 36 datasets (imbalance and #classes are themselves correlated in the suite) — report as descriptive, not causal.

## Per-class degradation (where the model breaks)

- **released** — lowest minority-class recall on: connect-4 (min-recall 0.00, C=3, imb=6.9); analcatdata_dmft (min-recall 0.05, C=6, imb=1.26); jm1 (min-recall 0.13, C=2, imb=4.17); kc1 (min-recall 0.23, C=2, imb=5.47); pc1 (min-recall 0.26, C=2, imb=13.4)

- **step-3000** — lowest minority-class recall on: pc1 (min-recall 0.00, C=2, imb=13.4); balance-scale (min-recall 0.00, C=3, imb=5.88); connect-4 (min-recall 0.00, C=3, imb=6.9); wall-robot-navigation (min-recall 0.00, C=4, imb=6.72); car (min-recall 0.00, C=4, imb=18.61)


**Methodology.** Primary metric = ROC-AUC (binary) / balanced accuracy (macro recall, multiclass). Per-class recall is TP/support from the query confusion matrix. Support/query = stratified split of a tight per-dataset subsample (see `real_suite_manifest.md`). Both models loaded via `serve/tabicl_predict.py`; `step-3000` is our ~2.57M-param from-scratch demo (weaker than the released ~27.6M weights by design).
