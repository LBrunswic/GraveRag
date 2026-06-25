# TabICL model-size scaling study (Sprint 9)

Held-out, **zero-shot / no-finetune** accuracy vs **trainable parameters**, measured through the **same Sprint-8 test-only harness** (36 OpenML-CC18 datasets, seeds [0, 1, 2], stratified support/query split, primary = ROC-AUC binary / balanced-accuracy multiclass). Every model verifies **no weight changed** via a **3-moment statistical checksum** (per parameter tensor: sum, sum-of-squares, element count, all in float64, hashed — `param_checksum`), computed **after fit** and **after predict**; the **first run's after-fit hash** is the cross-run baseline, so every later run confirms **after-fit == after-predict AND the after-fit hash is constant across all runs** (`weights_unchanged` — zero gradient updates; 540/540 runs). This is a statistical-moment hash, *not* a byte-for-byte tensor comparison, but it is value-sensitive enough to flag any weight update.

## Honesty framing

- The four **trained** points are **compute-matched on STEPS (3000) / prior budget, NOT on FLOPs**. At these scales per-step wall-clock is CPU-`mix_scm`-prior-bound, so all sizes saw the same 3000 steps; only model size varies.
- The **released anchor** conflates size + steps + **v2 nanoprior** + data + scale. It is a reference ceiling, **not** the endpoint of the trained curve (different compute budget and a different, stronger prior).

## Scaling verdict

- **accuracy scales with size — monotone increasing and well above the across-seed noise floor**.
  - **The +0.213 smallest→largest gain is a *blended* magnitude** (it averages binary ROC-AUC, chance 0.5, with multiclass balanced-acc, chance 1/C). De-mixed, the gain is **+0.105 binary AUC** and **+0.310 multiclass balanced-acc** — see "De-mixed scaling" below. Do not quote +0.213 as a single accuracy gain.

- Trained suite-means by size: 0.54M=0.473, 2.02M=0.552, 8.09M=0.592, 20.76M=0.686.

- **Paired smallest→largest** (same 36 datasets): **+0.213** (SE 0.030 ≈ 7.0× SE), larger wins on **35/36** datasets. Across-**seed** noise floor = **0.013** (real effect ≫ noise: **True**).

- Strictly monotone in size? **True** (step-to-step diffs [0.0792, 0.04, 0.0936]). Min per-class recall monotone-increasing with size? **True** ([0.1003, 0.166, 0.3009, 0.3168]).

- Best trained = **20.76M** (mean 0.686); released anchor = **0.8687**; gap best-trained→released = **0.183** (conflates size+steps+prior+data, not size alone).


![scaling](size_scaling.png)


## Per-size aggregate table

| model | kind | params | mean primary | std | median | IQR | min | max | mean min-class recall |
|---|---|---|---|---|---|---|---|---|---|
| p535194 | trained | 535,194 | 0.473 | 0.282 | 0.415 | 0.551 | 0.069 | 0.960 | 0.100 |
| p2019690 | trained | 2,019,690 | 0.552 | 0.276 | 0.558 | 0.555 | 0.109 | 0.968 | 0.166 |
| p8093914 | trained | 8,093,914 | 0.592 | 0.251 | 0.615 | 0.436 | 0.145 | 0.982 | 0.301 |
| p20756106 | trained | 20,756,106 | 0.686 | 0.207 | 0.718 | 0.335 | 0.215 | 0.986 | 0.317 |
| released | anchor | 27,552,250 | 0.869 | 0.164 | 0.910 | 0.139 | 0.224 | 0.999 | 0.665 |


**Notes.** Primary metric per dataset is averaged over seeds, then averaged across the 36 datasets (mean) with across-dataset std/IQR. `mean min-class recall` is the across-suite mean of each dataset's minority-class recall — the Sprint-8 minority-collapse signal. Param counts are measured at runtime from the loaded model.

## De-mixed scaling — binary AUC vs multiclass balanced-acc

The `mean primary` column above (and the headline **+0.213** smallest→largest gain) **blends two different chance baselines**: **ROC-AUC** on the 17 binary datasets (chance 0.5) and **balanced accuracy** on the 19 multiclass datasets (chance 1/C). The blended number is **not a clean magnitude** — it must be de-mixed by task type, exactly as the Sprint-8 spread benchmark does. Computed offline from `size_scaling.json` → `per_dataset`, using the per-dataset `primary_metric` field already recorded in the suite manifest (`roc_auc` ⇒ binary, `balanced_accuracy` ⇒ multiclass); no re-derivation. Per model: seeds averaged first (`primary_mean`), then averaged within each task slice.

| model | params | mixed primary | binary AUC (n=17, chance 0.5) | multiclass bacc (n=19, chance 1/C) |
|---|---|---|---|---|
| p535194 | 0.54M | 0.473 | 0.747 | 0.228 |
| p2019690 | 2.02M | 0.552 | 0.809 | 0.323 |
| p8093914 | 8.09M | 0.592 | 0.807 | 0.400 |
| p20756106 | 20.76M | 0.686 | 0.851 | 0.538 |
| released (anchor) | 27.55M | 0.869 | 0.895 | 0.845 |

**Smallest→largest trained, de-mixed:** binary AUC **+0.105** (0.747 → 0.851), multiclass balanced-acc **+0.310** (0.228 → 0.538), vs the mixed **+0.213**. So the headline **+0.213 is a blended magnitude** that sits between two very different size effects: the smallest model is already a competent binary ranker (AUC 0.747), so size buys only +0.105 there, while **most of the size gain is multiclass** (+0.310 balanced-acc). Note the **multiclass-bacc slice is strictly monotone in size** (0.228 → 0.323 → 0.400 → 0.538), whereas the **binary-AUC slice is near-flat/noisy** in the 2–8M middle (0.809 vs 0.807) — i.e. the clean monotone size signal is carried by the multiclass tasks. Read the two columns separately; do not quote +0.213 as a single accuracy gain.

**Reusable de-mix (offline, no GPU)** — survives any size-set regeneration because it reads the model keys and task type straight from the artifact:

```python
import json
d = json.load(open("size_scaling.json"))
def demix(per_dataset_for_one_model):
    """Split a model's per-dataset scores by the recorded task type.
    Returns (binary_AUC_mean, n_binary, multiclass_bacc_mean, n_multiclass)."""
    binA = [v["primary_mean"] for v in per_dataset_for_one_model.values()
            if v["primary_metric"] == "roc_auc"]          # binary, chance 0.5
    mcB  = [v["primary_mean"] for v in per_dataset_for_one_model.values()
            if v["primary_metric"] == "balanced_accuracy"] # multiclass, chance 1/C
    return sum(binA)/len(binA), len(binA), sum(mcB)/len(mcB), len(mcB)
for m in d["meta"]["models"]:
    print(m, demix(d["per_dataset"][m]))
```

## Statistical backbone (Sprint 10.3, recomputed for the on-recipe size set)

Recomputed **offline from the existing per-run artifacts** (`size_scaling.json`, 540 runs) — no re-eval — by `compute_significance.py`, which now reads the **trained size set dynamically from the artifact** (`curve` entries with `kind=="trained"`, ordered by params): **{p535194, p2019690, p8093914, p20756106}**. The off-recipe 2.57M=`step-3000` point has been replaced by the on-recipe **2.02M sibling `p2019690`**, and the trained curve is now **strictly monotone in size** (0.473 → 0.552 → 0.592 → 0.686). Unit of analysis = the **36 seed-averaged per-dataset primary scores** (seeds [0,1,2] averaged first); bootstrap = 10,000 resamples, RNG seed 0; α = 0.05. Numbers in `significance_stats.json` (`S9`).

### Per-size error bars — seed noise vs across-dataset spread

| model | params | suite-mean | seed SE (n=3) | across-dataset bootstrap 95% CI |
|---|---|---|---|---|
| p535194 | 0.54M | 0.473 | 0.0027 | [0.383, 0.565] |
| p2019690 | 2.02M | 0.552 | 0.0011 | [0.461, 0.642] |
| p8093914 | 8.09M | 0.592 | 0.0028 | [0.511, 0.677] |
| p20756106 | 20.76M | 0.686 | 0.0016 | [0.618, 0.752] |

**Read this carefully:** the **seed SE is tiny (≤0.003)** — runs are near-deterministic given the support split — but the **across-dataset bootstrap CIs are wide (±0.07–0.09) and overlap** between adjacent sizes, because the suite spans easy→hard datasets. The size signal is therefore **only visible in the *paired* (per-dataset) tests below, not in the unpaired CIs** — a classic small-N, high-between-dataset-variance situation. Do **not** read the overlapping unpaired CIs as "no size effect".

### Omnibus + pairwise significance (paired over the 36-dataset suite)

- **Friedman** over the 4 trained sizes: χ²(3) = **70.6, p = 3.1e-15** → the four sizes are **not** all equal (reject).
- **Average ranks** (1 = best): p20756106 **1.31** < p8093914 **2.17** < p2019690 **2.75** < p535194 **3.78**. The ranks are now **monotone in size** — no dip (the old curve's 2.57M-out-ranks-8.09M inversion is gone now that the off-recipe point is replaced).
- **Critical-difference diagram:** `cd_diagram_size_scaling.png` (Nemenyi CD = 0.782). The Nemenyi bar (low power) ties some adjacent sizes; the **actual pairwise verdicts use Wilcoxon-Holm** (more powerful, pool-independent — Benavoli 2016):

| pair (A vs B) | Δ = A−B (primary) | paired bootstrap 95% CI | W/T/L | p (Holm) | verdict |
|---|---|---|---|---|---|
| 0.54M vs 2.02M | −0.079 | [−0.110, −0.051] | 3/0/33 | <1e-4 | **2.02M ≫ 0.54M** |
| 0.54M vs 8.09M | −0.119 | [−0.165, −0.075] | 4/1/31 | <1e-4 | **8.09M ≫ 0.54M** |
| 0.54M vs 20.76M | −0.213 | [−0.272, −0.157] | 0/1/35 | <1e-4 | **20.76M ≫ 0.54M** |
| 2.02M vs 8.09M | −0.040 | [−0.069, −0.009] | 9/0/27 | <1e-3 | **8.09M > 2.02M (monotone, no dip)** |
| 2.02M vs 20.76M | −0.134 | [−0.181, −0.088] | 3/0/33 | <1e-4 | **20.76M ≫ 2.02M** |
| 8.09M vs 20.76M | −0.094 | [−0.135, −0.055] | 7/1/28 | <1e-3 | **20.76M > 8.09M** |

**Verdict — the S9 size effect survives and is now monotone.** Every one of the 6 pairs is significant under Wilcoxon-Holm (α=0.05), and **each larger model beats each smaller one** — including the previously-inverted middle pair, where **8.09M now beats 2.02M** (+0.040, 27/9 wins, p_Holm<1e-3). The headline **smallest→largest gain (+0.213, 35/36 datasets) is highly significant**. The earlier "8.09M dip / 2.57M>8.09M / larger-models-more-undertrained" finding was an artifact of the off-recipe 2.57M `step-3000` point and **no longer holds**: with the on-recipe 2.02M sibling the curve is strictly monotone. Claims are reported from Wilcoxon-Holm, with the CD diagram as a visual summary only.

> **Caveat (unchanged):** these are *paired-consistency* results on 36 datasets at a fixed 3000-step / fixed-prior budget — they establish that size *changes* zero-shot accuracy in a consistent, monotone direction, **not** a fittable scaling exponent. The released anchor (27.55M) is excluded from these tests (different compute/prior budget). **train/val cross-entropy is not in the artifacts**, so the optional CE-vs-params panel is deferred until CE is persisted alongside the eval runs.

![cd](cd_diagram_size_scaling.png)
