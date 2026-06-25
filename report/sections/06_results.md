# Results

This section reports four studies, each with a fixed, pre-declared protocol and a
paired significance backbone. We first define the metrics and statistical tests
used throughout, then present (a) a reproduction of the released TabICLv2 headline
claim, (b) a test-only zero-shot accuracy-spread benchmark, (c) a model-size
scaling study, and (d) a retrieval ablation for the RAG pipeline. Every number
below is taken verbatim from the result artifacts cited inline; nothing is
re-estimated in prose.

## Metrics and statistical methods

**Classification quality.** We report task-appropriate primary metrics rather than
raw accuracy, which is misleading under class imbalance:

- **Balanced accuracy (macro-recall)** for multiclass tasks:
  $\mathrm{bacc} = \frac{1}{C}\sum_{c=1}^{C}\mathrm{recall}_c$, the unweighted mean
  of per-class recalls over $C$ classes. Chance level is $1/C$.
- **ROC-AUC** for binary tasks: the rank-based area under the ROC curve, chance
  level $0.5$. ROC-AUC is threshold-free but is *rank-only* and **not** a proper
  scoring rule.
- **Adjusted balanced accuracy** for any aggregate that mixes binary and multiclass
  tasks, which otherwise have different chance baselines:
  $$\mathrm{adj\text{-}bacc} = \frac{\mathrm{bacc} - 1/C}{1 - 1/C},$$
  rescaling so that $0 =$ chance and $1 =$ perfect for every task regardless of
  $C$. We use this as the only legitimate cross-task scalar.
- **Per-class / minority-class recall** is reported alongside every headline,
  because a strong macro average can still hide a collapsed minority class.

Binary and multiclass scores are **never averaged directly**; where a single
spread number is shown for continuity we flag the scale mismatch and provide the
de-mixed split. **Log-loss / Brier are not reported**: the harness stored
`roc_auc`, `balanced_accuracy`, and per-class recall but **no predicted
probabilities**, so a proper scoring rule cannot be computed retroactively
(`tabicl_repro/results/significance_stats.json`, key `S8_log_loss`).

**Retrieval quality.** For the RAG ablation we report **precision@$k$** (fraction
of the top-$k$ that are relevant), **nDCG@$k$** (rank-discounted gain normalised by
the ideal ordering), and **MRR** (mean reciprocal rank of the first relevant hit).
Recall@$k$ is reported but de-emphasised because many queries have
$|\mathrm{GT}| \gg k$, capping recall@10 at $k/|\mathrm{GT}|$ by construction
(`eval/results/metrics.md`).

**Significance.** Two models are compared with the **Wilcoxon signed-rank test**
over per-dataset (or per-query) paired scores. For $k \geq 3$ models we run the
**Friedman** omnibus test, then make pairwise claims with **Wilcoxon tests under
Holm step-down correction** (more powerful and pool-independent than a Nemenyi
mean-ranks post-hoc; a critical-difference diagram is shown as a visual summary
only). All confidence intervals are **percentile bootstrap** (paired bootstrap for
A/B deltas), $B = 10{,}000$ resamples, RNG seed 0, $\alpha = 0.05$
(`significance_stats.json`, `_meta`). With our small dataset counts these
non-parametric tests have limited power, so we caveat tiny-scale trends explicitly
and never claim significance the sample size cannot support.

## (a) Benchmark reproduction: released TabICLv2

We first confirm the *direction* of the TabICLv2 headline claim — that the released
weights, used **with no per-dataset tuning**, top strong tabular baselines on
average rank. This is a deliberately cheap **subset** run (8 OpenML datasets
subsampled to $\leq 6000$ rows, single seeded split, 48 s wall-clock on one
RTX 4090 Laptop GPU), not the full TabArena/TALENT benchmark
(`tabicl_repro/results/results.md`).

| Model | Average rank | Wins (rank-1 datasets) |
|---|---|---|
| **TabICLv2 (released)** | **1.125** | **7 / 8** |
| RandomForest | 2.250 | 1 / 8 |
| HistGradientBoosting | 2.625 | 0 / 8 |

Out of the box, TabICLv2 achieved the best average rank (**1.125**), winning 7 of 8
datasets — all 4 regression tasks (R$^2$ on `cpu_act`, `houses`, `wine_quality`,
`abalone`) and 3 of 4 classification tasks, losing only `credit-g` to RandomForest.
This reproduces the qualitative claim of arXiv 2602.11139. The result is
**directional only**: baselines are sklearn defaults (a weaker bar than the paper's
tuned AutoGluon/RealTabPFN ensembles), with a single split per dataset and no CV
(`results.md`, caveats).

## (b) Zero-shot accuracy spread (36 OpenML-CC18 datasets)

This is the core honesty benchmark: a **test-only, zero-shot, no-finetune**
evaluation over 36 license-documented OpenML-CC18 datasets spanning 2–26 classes
and class imbalance 1.0–18.6:1, seeds $[0,1,2]$, 216 runs. Every run asserts the
model weights are byte-identical before and after fit+predict (`weights_unchanged`
$=$ True on all runs — zero gradient updates), so this measures pure in-context
inference (`tabicl_repro/results/spread_benchmark.md`). We compare the **released**
weights ($\approx$27.55M params) against our from-scratch **step-3000** demo model
($\approx$2.57M).

| Model | $n$ | mean | std | min | median | IQR | max | mean min-class recall |
|---|---|---|---|---|---|---|---|---|
| released | 36 | **0.869** | 0.164 | 0.224 | 0.910 | 0.139 | 0.999 | 0.665 |
| step-3000 | 36 | **0.626** | 0.242 | 0.192 | 0.685 | 0.442 | 0.983 | 0.256 |

We report the *distribution*, not just the mean: the released model is both higher
and far tighter (IQR 0.139 vs 0.442). The worst dataset for both is
`analcatdata_dmft` (released 0.224, step-3000 0.192). Paired over the 36
seed-averaged per-dataset scores, the released model beats step-3000 by
$\Delta = +0.242$, paired-bootstrap 95% CI $[+0.168, +0.322]$, **Wilcoxon
$p = 5.8\times10^{-11}$**, win/tie/loss $= 35/0/1$
(`significance_stats.json`, `S8_overall_primary`).

**De-mixed — the gap is almost entirely multiclass.** The "primary" mean above
mixes ROC-AUC (binary, chance 0.5) with balanced accuracy (multiclass, chance
$1/C$). Splitting by task type tells the real story:

| Task slice | $n$ | metric (chance) | released | step-3000 | paired $\Delta$ (95% CI) | Wilcoxon $p$ | W/T/L |
|---|---|---|---|---|---|---|---|
| binary | 17 | ROC-AUC (0.5) | 0.895 [0.855, 0.932] | 0.848 [0.808, 0.890] | **+0.047** [+0.032, +0.064] | $3.1\times10^{-5}$ | 16/0/1 |
| multiclass | 19 | bal-acc ($1/C$) | 0.845 [0.744, 0.929] | 0.428 [0.365, 0.495] | **+0.417** [+0.325, +0.507] | $3.8\times10^{-6}$ | 19/0/0 |

On binary AUC the under-trained model is only $-0.047$ behind — already a strong
ranker. On multiclass it **collapses to balanced accuracy 0.428** (barely above
chance on the many-class sets) against released 0.845, a $+0.417$ gap that is
significant on all 19/19 datasets. The single 0.626 spread mean hides a competent
binary ranker bolted to a multiclass collapse
(`significance_stats.json`, `S8_demixed`).

The chance-corrected cross-task aggregate (**adjusted balanced accuracy**)
confirms this without the scale mismatch: released $0.681$ $[0.581, 0.775]$ vs
step-3000 $0.350$ $[0.280, 0.423]$, paired $\Delta = +0.331$ $[+0.248, +0.419]$,
$p = 9.6\times10^{-10}$ (`S8_adjusted_balanced_acc_all_tasks`).

**Minority collapse has two distinct drivers** (Spearman, 36 datasets, reported as
separate, observational correlations because imbalance and $C$ are themselves
confounded in this suite):

| Model | $\rho$(imbalance, min-recall) | $\rho$(#classes, min-recall) |
|---|---|---|
| released | $-0.42$, $p=0.011$ | $+0.35$, $p=0.036$ |
| step-3000 | $+0.01$, $p=0.95$ | $-0.75$, $p<10^{-4}$ |

The released model's minority recall tracks **class imbalance**; the under-trained
step-3000 model instead abandons minority classes as the task becomes more
**multiclass** ($\rho = -0.75$) — exactly mirroring the multiclass balanced-accuracy
collapse above (`significance_stats.json`, `S8_minority_collapse_spearman`).

![Zero-shot accuracy spread across 36 OpenML-CC18 datasets: per-dataset distribution and minority-class recall for the released weights vs the step-3000 demo model.](figures/spread_benchmark.png)

## (c) Model-size scaling

Holding prior, step budget, suite, context, and seeds fixed and varying **only the
trainable parameter count**, we sweep four from-scratch models through the same
Sprint-8 test-only harness (36 datasets, seeds $[0,1,2]$, 540 runs), plus the
released anchor (`tabicl_repro/results/size_scaling.md`).

| Model | kind | params | mean primary | std | IQR | mean min-class recall |
|---|---|---|---|---|---|---|
| p535194 | trained | 535,194 | 0.473 | 0.282 | 0.551 | 0.100 |
| p2019690 | trained | 2,019,690 | 0.552 | 0.276 | 0.555 | 0.166 |
| p8093914 | trained | 8,093,914 | 0.592 | 0.251 | 0.436 | 0.301 |
| p20756106 | trained | 20,756,106 | 0.686 | 0.207 | 0.335 | 0.317 |
| released | anchor | 27,552,250 | 0.869 | 0.164 | 0.139 | 0.665 |

**Accuracy scales with size.** The paired smallest$\rightarrow$largest gain (same 36
datasets, $0.54$M $\rightarrow$ $20.76$M) is $+0.213$ (SE $0.030$, $\approx 7.0\times$
SE), with the larger model winning on **35/36** datasets (one tie). The across-seed
noise floor is only $0.013$, so the effect is far above seed noise. The **Friedman**
omnibus over the four trained sizes rejects equality decisively:
$\chi^2(3) = 70.6$, $p = 3.1\times10^{-15}$. Average ranks are **monotone in size** —
$20.76$M $1.31 <$ $8.09$M $2.17 <$ $2.02$M $2.75 <$ $0.54$M $3.78$
(`significance_stats.json`, `S9`).

All six pairwise Wilcoxon-Holm comparisons are significant ($\alpha = 0.05$):

| Pair (A vs B) | $\Delta$ (A $-$ B) | 95% CI | W/T/L | $p_{\mathrm{Holm}}$ | Verdict |
|---|---|---|---|---|---|
| 0.54M vs 2.02M | $-0.079$ | $[-0.110, -0.051]$ | 3/0/33 | $<10^{-4}$ | 2.02M $\gg$ 0.54M |
| 0.54M vs 8.09M | $-0.119$ | $[-0.165, -0.075]$ | 4/1/31 | $<10^{-4}$ | 8.09M $\gg$ 0.54M |
| 0.54M vs 20.76M | $-0.213$ | $[-0.272, -0.157]$ | 0/1/35 | $<10^{-4}$ | 20.76M $\gg$ 0.54M |
| 2.02M vs 8.09M | $-0.040$ | $[-0.069, -0.009]$ | 9/0/27 | $<10^{-3}$ | **8.09M $>$ 2.02M (monotone, no dip)** |
| 2.02M vs 20.76M | $-0.134$ | $[-0.181, -0.088]$ | 3/0/33 | $<10^{-4}$ | 20.76M $\gg$ 2.02M |
| 8.09M vs 20.76M | $-0.094$ | $[-0.135, -0.055]$ | 7/1/28 | $<10^{-3}$ | 20.76M $>$ 8.09M |

**The curve is strictly monotone in size; the earlier "8.09M dip" was an off-recipe
artefact.** Every one of the six pairs is significant under Wilcoxon-Holm and **each
larger model beats each smaller one** — including the middle pair, where 8.09M now beats
2.02M ($-0.040$, 27/9 wins, $p_{\mathrm{Holm}} < 10^{-3}$). The previously reported dip
came from a single **off-recipe checkpoint**: the old 2.57M curve point (`step-3000`) was
trained by a different pipeline than the rest of the sweep; replacing it with the
on-recipe 2.02M sibling (`p2019690`) removes the apparent non-monotonicity (the size
signal is carried by the multiclass tasks, where balanced accuracy scales
$0.228 \to 0.323 \to 0.400 \to 0.538$; the lone $-0.002$ binary-AUC wobble at 8.09M is
inside the $0.013$ seed-noise floor). Reassuringly, **minimum per-class recall also rises
monotonically with size** ($0.100 \to 0.166 \to 0.301 \to 0.317$): bigger models recover
the minority classes the small ones abandon. The best trained model (20.76M, 0.686) still
trails the released anchor (0.869) by $0.183$, but that gap conflates size with steps,
the v2 nanoprior, and data — it is **not** size alone.

The unpaired across-dataset bootstrap CIs ($\pm0.07$–$0.09$) overlap between
adjacent sizes because the suite spans easy and hard datasets; the size signal is
visible only in the **paired** tests. This is a paired-*consistency* result, **not**
a fittable scaling exponent.

![Zero-shot accuracy vs trainable parameters (log-x), released anchor shown as a separate marker at a different compute budget.](figures/size_scaling.png)

![Critical-difference diagram (Nemenyi CD = 0.782) for the four trained sizes; average ranks are monotone in size (20.76M 1.31 < 8.09M 2.17 < 2.02M 2.75 < 0.54M 3.78). The Nemenyi bar (low power) ties only the two middle sizes (2.02M and 8.09M); the Wilcoxon-Holm tests above separate all six pairs.](figures/cd_diagram_size_scaling.png)

## (d) RAG retrieval ablation

We ablate the retrieval pipeline over **30 diverse labelled queries** with
deterministic, regex-derived programmatic ground truth, parsed once and reused so
configs differ *only* in the retrieval channel/fusion (`eval/results/metrics.md`).

| config | P@5 | P@10 | MRR@10 | nDCG@5 | nDCG@10 | hit@10 | lat (s) |
|---|---|---|---|---|---|---|---|
| i_fts (FTS/BM25, filters on) | 0.947 | 0.923 | 0.944 | 0.948 | 0.955 | 0.967 | 0.024 |
| ii_dense (bge-m3, filters on) | 0.907 | 0.870 | 0.911 | 0.911 | 0.907 | 0.933 | 0.024 |
| iii_hybrid (dense+FTS RRF) | 0.920 | 0.893 | 0.939 | 0.929 | 0.931 | 0.967 | 0.027 |
| iv_hybrid_tabicl (+TabICL channel) | 0.920 | 0.860 | 0.933 | 0.929 | 0.908 | 0.933 | 0.093 |
| s_hybrid_nofilter (filters OFF) | 0.473 | 0.473 | 0.543 | 0.483 | 0.481 | 0.700 | 0.031 |

**The TabICL row-embedding channel washes out.** Adding it on top of the hybrid
baseline (iv $-$ iii) changes nothing at the top and slightly hurts deeper:
P@5 $+0.000$, **P@10 $-0.033$**, MRR@10 $-0.006$, nDCG@5 $+0.000$, nDCG@10
$-0.023$. It reshuffles every result (mean top-10 overlap 6.5/10, list changed on
30/30 queries) yet the aggregate barely moves, lowers P@10 on 6 queries and raises
it on none, and costs $\approx 3.4\times$ latency (27 ms $\to$ 93 ms). Paired-bootstrap
over the 30 queries puts every iv $-$ iii CI across zero (e.g. P@10 $[-0.05, +0.007]$)
and no sign test is significant (min $p = 0.22$), so we report **no detectable
TabICL lift** (`significance_stats.json`, `S5_tabicl_channel_iv_vs_iii`).

**Structured pre-filters are the dominant precision lever.** Turning them off
(`s_hybrid_nofilter`) collapses P@5 from 0.920 to 0.473 and hit@10 from 0.967 to
0.700. The two core channels — structured pre-filters plus the dense/FTS hybrid —
carry essentially all the retrieval quality; the cross-table TabICL fusion channel
is kept **off by default** and retained as an ablation-only toggle.
