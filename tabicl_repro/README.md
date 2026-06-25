# tabicl_repro — TabICLv2 headline-claim reproduction (small subset)

A tight, seeded, reproducible check of the **TabICLv2** headline claim
(arXiv **2602.11139**, SODA/Inria): the *released* TabICLv2 weights, used **with
no per-dataset tuning**, match or beat strong tabular baselines and rank best on
average across standard benchmarks (TabArena / TALENT, whose datasets come from
OpenML).

This is a **SUBSET** (8 small/medium OpenML datasets, subsampled), **not** the
full benchmark — a cheap directional confirmation that runs in under a minute on
a single 16 GB GPU.

## What it does

For each dataset it fits three models with **default** hyper-parameters on one
fixed, seeded train/test split (stratified for classification) and scores them:

| model | source | notes |
|---|---|---|
| **TabICLv2** | `tabicl.TabICLClassifier` / `TabICLRegressor` | released v2 weights, defaults (`n_estimators=8`), `device="cuda"` |
| HistGradBoost | sklearn `HistGradientBoosting{Classifier,Regressor}` | defaults |
| RandomForest | sklearn `RandomForest{Classifier,Regressor}` | defaults, `n_jobs=-1` |

Metrics: classification = accuracy + balanced-accuracy + ROC-AUC; regression =
R² + RMSE. Each model then gets an **average rank** across datasets by a single
higher-is-better primary metric (ROC-AUC for binary, balanced-acc for
multiclass, R² for regression) — the paper's framing. Lowest average rank wins.

### Datasets (all standard OpenML ids used by TabArena / TALENT / CC18 / AMLB)

| name | OpenML id | task | rows (full) |
|---|---|---|---|
| credit-g | 31 | binary clf (has categoricals) | 1000 |
| phoneme | 1489 | binary clf | 5404 |
| qsar-biodeg | 1494 | binary clf (41 feats) | 1055 |
| jannis | 41168 | multiclass(4) clf | 83733 (subsampled) |
| cpu_act | 197 | regression | 8192 |
| houses | 537 | regression (california) | 20640 (subsampled) |
| wine_quality | 287 | regression | 6497 (subsampled) |
| abalone | 44956 | regression | 4177 |

Rows are subsampled to a cap (default 6000 total → ≤4200 train, stratified for
classification) so every dataset fits comfortably in 16 GB and runs fast. A
shared preprocessing (ordinal-encode categoricals, median-impute NaNs) is
applied so all three models see the same numeric matrix (RandomForest cannot
take strings/NaNs); TabICL applies its own normalization on top.

## How to run

```bash
source /home/maxbrain/miniconda3/etc/profile.d/conda.sh && conda activate tabcl
pip install openml            # one-time; the rest (tabicl, sklearn, torch) is already in the env
cd /home/maxbrain/TabCL/tabicl_repro
python run_benchmark.py                 # full subset on CUDA (~50 s incl. first-time downloads)
```

Useful flags:

```bash
python run_benchmark.py --subsample 3000        # smaller/faster
python run_benchmark.py --device cpu            # no GPU
python run_benchmark.py --only credit-g,abalone # restrict to specific datasets
python run_benchmark.py --seed 1                # different seed
```

Outputs (regenerated each run):
- `results/results.json` — full machine-readable results + meta + ranks.
- `results/results.md` — per-dataset tables, rank matrix, average-rank summary,
  and a paragraph comparing to the paper's claim.

First run downloads the OpenML datasets (cached under `~/scikit_learn_data`) and
the TabICLv2 checkpoints (cached under `~/.cache/huggingface`); re-runs are fully
offline and faster.

## Headline result (this run)

TabICLv2 took the **best average rank (1.125)** vs RandomForest (2.250) and
HistGradBoost (2.625), ranking #1 on **7 of 8** datasets — losing only `credit-g`
by a hair (ROC-AUC 0.8275 vs RandomForest's 0.8281). See `results/results.md`.

## Caveats (read before quoting these numbers)

1. **Subset, not the full benchmark.** 8 datasets, subsampled — ranks are
   indicative, not the paper's leaderboard.
2. **Baselines are sklearn defaults**, not tuned AutoGluon/CatBoost ensembles or
   RealTabPFN-2.5. The paper beats a much stronger field, so this is a *weaker*
   bar; clearing it confirms direction only.
3. **Single seeded split per dataset** (no cross-validation) for speed.
4. TabICLv2 uses the released checkpoints with all defaults — **no tuning**,
   which is the point of the claim.

The goal is to confirm the *direction* of the paper's claim cheaply. It does.
