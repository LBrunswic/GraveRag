---
topic: Model-size scaling analysis at tiny scale + reproducible MLflow logging schema
expert: evaluation-expert
date: 2026-06-23
sources:
  - https://arxiv.org/abs/2203.15556
  - https://arxiv.org/html/2102.06701v2
  - https://mbrenndoerfer.com/writing/power-laws-deep-learning-neural-network-scaling
  - https://arxiv.org/abs/2502.05564
  - https://arxiv.org/abs/2511.08667
  - https://mlflow.org/docs/latest/ml/tracking/
  - https://mlflow.org/docs/latest/python_api/mlflow.html
confidence: medium
---

# Model-size scaling analysis at tiny scale + reproducible MLflow logging schema

## Key takeaways
- **Do not over-fit a scaling "law" at TabCL's tiny scale.** Classic neural scaling laws are stated for
  **loss vs compute/params/data on a log-log plot** (an approximately straight line), and they are fit over
  *many orders of magnitude*. S9 has ~4 trained sizes (~0.5M / 2.57M / ~8M / ~20M) + a released ~27.6M
  anchor — that is **enough to show a trend, not to fit a credible power-law exponent**. Plot the points;
  only overlay a fit if the trend is monotone and you report its uncertainty.
- **Accuracy is a worse fit target than loss.** Scaling laws are cleanest on *cross-entropy loss*; **accuracy
  is bounded [0,1], noisier, and saturates**, so a straight log-log line is not expected. For S9, fit/trend
  on **held-out accuracy vs param-count with a log-scaled x-axis (linear y)**, and treat any line as a
  guide-to-the-eye unless R² and a bootstrap CI on the slope justify more.
- **Honest framing for S9:** the tabular-FM literature scales **data/context** (TabPFN-2.5 → 20× data cells;
  TabICL → 500K samples) far more than it advertises a clean **param-count→accuracy** law. So expect the
  size→accuracy signal to be **weak/noisy and well below SOTA**; report it as a *method demo*, state where it
  plateaus or fails to improve, and quantify how far below the released anchor we sit.
- **Compute-matched pitfall (the big one):** holding the **step budget fixed** while growing params means
  **larger models are increasingly under-trained** — Chinchilla (Hoffmann 2022) shows compute-optimal
  training couples params *and* tokens (~20 tokens/param), so a fixed-step sweep **confounds capacity with
  training adequacy**. This is acceptable for a demo but **must be documented explicitly**: the curve
  measures "accuracy at fixed prior+steps," not "best achievable at each size."
- **Other confounds to hold fixed across the sweep:** identical synthetic prior, identical per-dataset
  subsample caps, identical eval suite + context size, same seeds (and report seed variance). Vary **only**
  param-count.
- **MLflow schema:** one **experiment per study** (`S8_zeroshot_eval`, `S9_size_sweep`); **params** capture
  the config incl. **`param_count`** and architecture knobs; **tags** capture reproducibility metadata
  (git commit, ckpt path, suite version, phase); **metrics** capture per-dataset and aggregate scores
  (with `step` = dataset index where useful); **artifacts** capture the results table, spread plot, CD
  diagram, and checkpoint. Then `mlflow.search_runs(filter_string=...)` reconstructs the whole eval matrix.

## Details

### Fitting / reporting an accuracy-vs-params trend at tiny scale
- **Power-law identification** is a straight line of `log(loss)` vs `log(N)`; the **exponent (slope) is the
  robustly recoverable quantity**, the coefficient less so. With only ~4–5 points you cannot estimate an
  exponent with meaningful confidence — *say so*.
- **Extrapolation is unreliable** beyond the fitted range (both below the smallest and above the largest
  trained size); the released anchor at 27.6M is *inside* a sensible range but was trained on a *different*
  (much larger) prior/compute budget, so it is **not on the same compute-matched curve** — plot it as a
  distinct "released anchor" marker, not as another point on the fit.
- **Practical recipe for S9 plot:** x = param-count (**log scale**), y = held-out balanced accuracy (linear);
  one marker per trained size with an error bar (across-dataset bootstrap CI or seed std), the released
  anchor as a separate symbol, and—only if monotone—a light fitted line annotated with R². Add a horizontal
  reference for the released-weights accuracy to make "how far below SOTA" visible.
- **When a fit is NOT justified:** non-monotone points, <4 points, or CIs that overlap across sizes → just
  connect the points and report the ranked table; do not quote a scaling exponent.

### Compute-matched comparison checklist
| Hold fixed | Why |
|---|---|
| Synthetic prior / data generator | prior shift would confound size effect |
| Step budget (or document the fix) | fixed steps ⇒ big models undertrained (Chinchilla) |
| Eval suite + per-dataset subsample caps | different N changes ICL difficulty |
| Context/support size at eval | ICL accuracy depends on support size |
| Seeds (report variance) | tiny-scale runs are seed-sensitive |
| Headline metric (balanced acc) | comparability across the curve |

Note the honest caveat already in `plan.md` risks: "size sweep is a tiny-scale method demo … trend may be
weak/noisy … compute-match the points; report honestly." This entry operationalizes that.

### MLflow logging schema for a dataset × model × size eval matrix
**Entities:** *experiment* groups runs for one study; a *run* is one execution recording params/metrics/tags
+ artifacts. Use **one experiment per study** and **descriptive `run_name`s**.

Recommended layout (two viable patterns):
- **Pattern A — one run per (model_size × eval-suite)**, log per-dataset scores as metrics with
  `step = dataset_index` (and a metric-name suffix per dataset if you prefer flat keys). Cleanest for
  per-model summaries.
- **Pattern B — nested runs:** a **parent run per model_size**, **child run per dataset** (MLflow nested runs
  for exactly this "cross-validation/per-dataset folds" use case). Cleanest for per-dataset drill-down.
  Recommend **Pattern A for S9 summaries, Pattern B if per-dataset provenance matters**.

**What to log:**
- **Params** (`mlflow.log_params`, immutable, stored as strings): `param_count`, `embed_dim`,
  `col_num_blocks`, `row_num_blocks`, `*_nhead`, `row_num_cls`, `ff_factor`, `prior_name`, `n_steps`,
  `eval_seed`, `support_size`, `subsample_cap`, `model_source` (`trained|released`).
  *Keep values short — params are strings and are not meant for large blobs.*
- **Metrics** (`mlflow.log_metric(key, val, step=...)`, float, time/step-series): per-dataset
  `balanced_accuracy`, `roc_auc`, `log_loss`; aggregates `bacc_mean`, `bacc_std`, `bacc_min`, `bacc_iqr`;
  per-class minima e.g. `min_class_recall`. Use `step` for the dataset index or the training step.
- **Tags** (`mlflow.set_tag`, mutable, for search/filter): `git_commit`, `ckpt_path`, `suite_version`,
  `phase` (`train|eval`), `model_family` (`tabiclv2`), `host` (`node1`), `zero_shot=true`.
- **Artifacts** (`mlflow.log_artifact(s)`): `results.{json,csv}` (the full matrix), `spread_plot.png`,
  `cd_diagram.png`, per-class heatmap, and the `step-NNNN.ckpt` for training runs.

**Querying / reproducing the matrix:**
- `mlflow.search_runs(experiment_names=["S9_size_sweep"], filter_string="params.model_source='trained'")`
  returns a pandas DataFrame with `params.*`, `metrics.*` (last value), and `tags.*` columns → pivot to the
  accuracy-vs-params table directly. Filters support `metrics.bacc_mean > 0.6`, `params.param_count = '...'`
  (string compare), `tags.suite_version = 'v1'`.
- **Reproducibility tags are non-negotiable:** log `git_commit`, seeds (as params), `suite_version`, and the
  prior/config so any run is re-runnable. This satisfies the S9 gate ("MLflow-tracked accuracy-vs-params
  curve over ≥3 sizes + anchor, written conclusion").

**Project fit:** TabCL already has `mlops/tracking.py` (`track_run()` context manager, no-op-safe if the
server is down) and an MLflow 2.22.5 server on `node1` (SQLite + proxied artifacts, SSH-tunnelled). S8/S9
should reuse `track_run()` rather than calling `mlflow.*` directly, and run on `node1`.

## Open questions / to verify
- Confirm `mlops/tracking.py`'s `track_run()` signature accepts the param/tag/metric dicts above and whether
  it supports nested runs (Pattern B); if not, Pattern A is the safe default.
- Decide log-step convention for per-dataset metrics (step=dataset-index vs separate runs) — affects how the
  spread plot is rebuilt from `search_runs`.
- Whether the released-weights anchor should be a run in the same experiment (tagged `model_source=released`)
  — recommended yes, so one `search_runs` call returns the full curve including the anchor.
- Empirically: does our tiny sweep even produce a *monotone* accuracy-vs-params trend, or does seed/prior
  noise dominate? Determines whether any fit line is reportable (verify on `node1` once S9 runs).

## Sources
- [Hoffmann et al. 2022 — Training Compute-Optimal LLMs / "Chinchilla" (arXiv 2203.15556)](https://arxiv.org/abs/2203.15556) — params and tokens must scale together; fixed-step size sweeps undertrain big models.
- [Bahri et al. — Explaining Neural Scaling Laws (arXiv 2102.06701)](https://arxiv.org/html/2102.06701v2) — power-law regimes, resolution-limited breakdown, when scaling stops.
- [Brenndoerfer — Power Laws in Deep Learning / Neural Scaling](https://mbrenndoerfer.com/writing/power-laws-deep-learning-neural-network-scaling) — practical: log-log straight-line ID, exponent robust / coefficient noisy, extrapolation caveats.
- [TabICL (arXiv 2502.05564)](https://arxiv.org/abs/2502.05564) — tabular FM scales context/data (to 500K samples), not a clean param→accuracy law.
- [TabPFN-2.5 (arXiv 2511.08667)](https://arxiv.org/abs/2511.08667) — gains framed as data-cell scaling (20×), reinforcing the "tiny param sweep is a method demo" framing.
- [MLflow Tracking docs](https://mlflow.org/docs/latest/ml/tracking/) — experiment/run/params/metrics(step,timestamp)/tags/artifacts data model, nested runs, search_runs filter syntax.
- [MLflow Python API](https://mlflow.org/docs/latest/python_api/mlflow.html) — `log_param(s)`, `log_metric`, `set_tag`, `log_artifact(s)`, `search_runs` reference.
