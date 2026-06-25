---
topic: S10.3 statistical backbone for S5/S8/S9 — applied CIs + paired significance results & methodology decisions
expert: evaluation-expert
date: 2026-06-23
sources:
  - tabicl_repro/results/significance_stats.json
  - tabicl_repro/results/size_scaling.json
  - tabicl_repro/results/spread_benchmark.json
  - eval/results/metrics.json
  - https://jmlr.org/papers/v7/demsar06a.html
  - https://jmlr.org/papers/v17/benavoli16a.html
confidence: high
---

# S10.3 statistical backbone — applied results + methodology decisions

Recomputed **offline from existing per-run artifacts** (no re-eval). Reproducible script:
`tabicl_repro/compute_significance.py` → `significance_stats.json` + `cd_diagram_size_scaling.png`.
Bootstrap = 10,000 resamples, RNG seed 0, percentile 95% CI; α = 0.05.

## Headline verdicts (the numbers PMs will quote)

- **S9 size effect SURVIVES.** Friedman over the 4 trained sizes χ²(3) = **69.9, p = 4.5e-15**. Pairwise
  **Wilcoxon-Holm: all 6 pairs significant** at α=0.05. Smallest→largest (0.54M→20.76M) **+0.213, 35/36
  datasets, p_Holm < 1e-4**. Crucially the **8.09M dip is statistically real**: 2.57M *beats* 8.09M (+0.034,
  28/8 wins, **p_Holm = 0.005**) — "larger models more undertrained at fixed 3000 steps" is not seed noise.
- **S8 released ≫ step-3000 SURVIVES.** Paired Wilcoxon on the mixed primary Δ = **+0.242 [+0.168, +0.322],
  p = 5.8e-11, 35/0/1**.
- **S5 "no detectable TabICL-channel lift" SURVIVES.** Every iv−iii delta's paired-bootstrap CI **includes
  0**; no sign test significant (min p = 0.22). ΔP@10 = −0.020 [−0.050, +0.007], ΔnDCG@10 = −0.011
  [−0.030, +0.005], ΔMRR@10 = +0.021 [+0.000, +0.058] (lower bound exactly 0, rests on 2 changed queries).

## Methodology decisions made (reusable defaults)

1. **Unit of analysis = seed-averaged per-dataset score (N=36), NOT dataset×seed (N=108).** Averaging the 3
   seeds first respects independence (the textbook Demšar block design); 108 cells would treat correlated
   seeds as independent and inflate N. Seed variance is reported *separately* as error bars.
2. **Seed noise vs between-dataset spread are different beasts.** S9 seed SE is **≤0.003** (runs nearly
   deterministic given the support split) but across-dataset bootstrap CIs are **±0.07–0.09 and OVERLAP**
   between adjacent sizes. The size signal lives **only in the paired tests**, not the unpaired CIs — do not
   read overlapping unpaired CIs as "no effect". This is the single most important reporting nuance for S9.
3. **Wilcoxon-Holm over Nemenyi for the verdicts (Benavoli 2016) — confirmed empirically.** On the real S9
   numbers the **Nemenyi CD (0.782) ties the 3 larger models**, while **Wilcoxon-Holm separates all 6 pairs**.
   The CD diagram is the *visual summary*; the claims come from Wilcoxon-Holm.
4. **De-mix binary vs multiclass before aggregating — different chance baselines.** ROC-AUC (binary, chance
   0.5) and balanced accuracy (multiclass, chance 1/C) must not be averaged. For S8 the de-mix exposed that
   the released≫step gap is **almost entirely multiclass**: binary AUC Δ = +0.047 (p=3e-5, 16/1), multiclass
   bacc Δ = **+0.417** (p=3.8e-6, **19/0**); step-3000 is a competent binary ranker (AUC 0.85) that **collapses
   to bacc 0.428** on multiclass. The mixed "0.626 spread mean" hid this entirely.
5. **Adjusted balanced accuracy = (bacc − 1/C)/(1 − 1/C) for any cross-task aggregate** (0 = chance, 1 =
   perfect; same baseline for binary and multiclass). S8: released 0.681 vs step 0.350, Δ = +0.331, p = 9.6e-10.
6. **Minority collapse: report imbalance-correlation and #classes-correlation SEPARATELY.** They are different
   mechanisms *and* confounded in any real suite. Released collapse tracks **imbalance** (Spearman ρ = −0.42,
   p = 0.011), step-3000 collapse tracks **#classes** (ρ = −0.75, p < 1e-4). One Spearman would have masked
   that the two models fail for opposite reasons.
7. **Paired bootstrap + sign test for A/B retrieval deltas** (30 queries). Wide CIs by construction (~±0.03 on
   P@10) → only rules out large effects; honest framing for the S5 "washes out" conclusion.

## Gotchas / gaps discovered

- **log_loss not recoverable.** The S8/S9 run artifacts store `roc_auc` / `balanced_accuracy` / per-class
  recall but **no predicted probabilities**, so a proper scoring rule cannot be computed retroactively
  (re-running is out of scope). **Action for the harness owner:** persist `predict_proba` per query so future
  runs can report log-loss/Brier (TabArena's multiclass metric, calibration-aware).
- **train/val CE not in artifacts.** The optional S9 CE-vs-params panel is deferred until CE is logged
  alongside the eval runs (CE *is* in the MLflow training runs `tabcl-train`/`tabcl-size-sweep` step metrics —
  a future panel could join those).
- **Stats tooling missing offline:** `scikit_posthocs`, `autorank`, `statsmodels` are **not installed** in the
  `tabcl` env. Implemented Friedman / Wilcoxon-Holm / Nemenyi-CD by hand with `scipy.stats` + `matplotlib`
  (Nemenyi q_0.05 table inlined; k=4 → q=2.569, CD = q·√(k(k+1)/6N) = 0.782). Recommend adding these three if
  CD diagrams become routine, but the hand-rolled path is fully offline and verified.
- **MLflow Pattern A confirmed for summaries.** S5 logged via `mlops.tracking.track_run` to experiment
  `tabcl-rag-eval`: one run per config (`rag-eval--<config>`) carrying aggregate retrieval metrics + a
  `rag-eval-summary` run carrying iv−iii deltas/CIs/sign-p. `track_run` accepts the param/tag/metric dicts as
  expected; the logger (`eval/log_metrics_mlflow.py`) is **idempotent** (skips existing run names).

## Artifacts produced
- `tabicl_repro/results/significance_stats.json` — all numbers (S9/S8/S5).
- `tabicl_repro/results/cd_diagram_size_scaling.png` — Demšar CD diagram, 4 trained sizes.
- `tabicl_repro/compute_significance.py` — reproducible generator.
- `eval/log_metrics_mlflow.py` — S5→MLflow logger (experiment `tabcl-rag-eval`, exp id 5).
- Updated reports: `size_scaling.md`, `spread_benchmark.md`, `eval/results/metrics.md`.
