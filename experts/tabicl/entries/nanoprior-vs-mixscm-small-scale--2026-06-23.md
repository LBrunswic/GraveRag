---
topic: v1 mix_scm prior vs v2 nanoprior for the S9 small-scale size sweep — is the shipped prior good enough, and what does switching cost
expert: tabicl-expert
date: 2026-06-23
sources:
  - https://arxiv.org/html/2602.11139v1
  - https://www.emergentmind.com/papers/2602.11139
  - https://github.com/soda-inria/nanotabicl
  - "Local: external/tabicl/src/tabicl/prior/_prior_config.py + _dataset.py (mix_scm)"
  - "Local: external/nanotabicl/prior.py (nanoprior) + README.md"
  - "Local: tabicl_train/train_small.py (uses --prior_type mix_scm, --prior_device cpu)"
confidence: medium
---
# v1 mix_scm vs v2 nanoprior at small scale (S9 size sweep)

## Key takeaways
- **For the S9 size sweep, KEEP the shipped v1 `mix_scm` prior** (what `tabicl_train/train_small.py`
  already uses). Rationale: (a) size must be the *only* varied axis — reuse the turnkey
  `python -m tabicl.train` loop + the ckpt→sklearn bridge (`serve/tabicl_predict.py`) + the MLflow
  wiring; (b) at our toy budget (≈2.6M params, 3000 steps) the prior is **not** the dominant axis —
  the model is far too undertrained for prior diversity to express itself.
- **But be honest in the writeup:** the TabICLv2 paper shows the v1 prior **fails** the v2 architecture
  *at full scale* — "Pretraining TabICLv2 with the TabICL [v1] prior fails: the performance remains
  below TabICL and the validation loss degrades in the second half of the pretraining." The new v2
  prior is the **single largest ablation effect** (Fig. 10); a secondary summary quotes **>200 Elo**
  gain. So the gap from our trained points to the released anchor **conflates size + steps + prior**
  (released uses the v2 prior over ~35M synthetic datasets / 550K steps); do not attribute it to size
  alone.
- **Switching to the v2 nanoprior is a real glue cost, not a flag flip.** `external/nanotabicl` ships
  the v2 prior (`prior.py`) and v2 model (`model.py`) but **no training loop and no sklearn interface**
  (per its README). You would have to write: a batched dataloader over `rand_dataset_filtered` with a
  train/test split index, a loss/optim loop (adapt `nanoTabPFN/train.py` or the modded-nanotabpfn
  speedrun), y-standardization for regression, **and** a checkpoint→`TabICLClassifier` bridge (which
  does not exist for `NanoTabICLv2` — so you lose the existing serve/MLflow/eval path). That breaks the
  "one varied axis" property of the sweep.
- **Optional, off the critical path:** if time allows, add **one** nanoprior-trained point at the
  existing ~2.6M size as a *separate prior-ablation* run (clearly labelled), not as a sweep point — to
  sanity-check whether the v2 prior helps even at toy scale. Treat as nice-to-have.
- **Embedding extraction preprocessing:** do **not** hand-feed `clf.model_` raw tensors; go through
  `clf.fit/predict` with `n_estimators=1` + the `row_interactor` hook so the official `EnsembleGenerator`
  preprocessing is applied. Full recipe in `entries/row-embedding-aggregation-nestimators--2026-06-23.md`.

## Details

### What each prior is
- **v1 `mix_scm`** (shipped, used now): `tabicl/prior/_dataset.py:PriorDataset(prior_type="mix_scm")`.
  Mixes MLP-SCM and Tree-SCM structural causal models — `DEFAULT_FIXED_HP["mix_probs"]=(0.7, 0.3)`
  (70% MLP-SCM, 30% Tree-SCM, `tree_model="xgboost"`), regression→classification via `Reg2Cls`
  (`cat_prob=0.2`, `permute_features/labels=True`). Sampled HPs (num_layers, hidden_dim, activations,
  noise) in `_prior_config.py:DEFAULT_SAMPLED_HP`. This is **TabICLv1's** synthetic engine; the trainer
  that ships it is the v1 loop training the **v2 architecture class**.
- **v2 nanoprior** (`external/nanotabicl/prior.py`): a random-computation-graph SCM
  (`rand_cauchy_graph` → `rand_node_func`/`rand_func` family: lin/quad/GP/tree/MLP/EM/prod functions,
  rich `acts` incl. TabICLv2-new ops) with **ExtraTrees OOB filtering** (`rand_dataset_filtered`:
  `ExtraTreesRegressor(n_estimators=25, oob_score=True)`, bootstrap p-value `< 0.05` → keep only
  learnable tasks). README lists the simplifications vs the *real* v2 prior (no correlated scalar
  sampling, no graph filtering/pruning, cat converters always use k dims, cat-size limit 100). So
  nanoprior ≈ "faithful-but-simplified v2 prior", explicitly said to "perform similarly well in our
  (smaller-scale) experiments".

### Is mix_scm "good enough" for our demo?
- **At our budget: yes, for a method demo.** The paper's prior-failure signal appears "in the **second
  half** of pretraining" (i.e. after hundreds of thousands of steps). Our run is 3000 steps — orders of
  magnitude short — so the v1-prior pathology has no room to manifest; capacity/steps dominate. The
  measured `step-3000` train-acc 0.688 reflects undertraining, not prior choice.
- **At full scale: no.** The paper is explicit that the v1 prior breaks the v2 architecture and the v2
  prior is the largest single improvement. The released anchor's strength is *substantially* the prior.
  This is the honest caveat to record in the S9 conclusion.

### Cost of switching (concrete)
1. Dataloader: sample `B` datasets via `rand_dataset_filtered(x_cat_sizes, y_cat_sizes, n_samples)`,
   stack to `(B, n_train+n_test, n_cols)` + `y_train`, pad/group features. The ExtraTrees filter loop
   rejects datasets until `pval<0.05` → **CPU-bound, variable latency** (sklearn ExtraTrees per attempt);
   may need a pre-generated dump like nanoTabPFN's HDF5 path for throughput.
2. Loop: adapt `nanoTabPFN/train.py` (schedulefree AdamW, CE/quantile loss, clip) or the speedrun;
   nanoprior outputs raw columns (you standardize/group yourself; model standardizes X on train only).
3. Bridge: `NanoTabICLv2` is **not** loadable by `TabICLClassifier` → no reuse of `tabicl_predict.py`,
   the S8 harness, or the MLflow ckpt-artifact path without writing a new predictor. **This is the
   biggest hidden cost** and the main reason to keep `mix_scm` for the sweep.

## Open questions / to verify
- Empirical: at ~2.6M params / a few-k steps, does nanoprior beat mix_scm on the S8 held-out suite, or
  is the difference within seed noise? (Needs the optional ablation run.)
- nanoprior batch throughput on `node1` with the ExtraTrees filter in the loop — fast enough online, or
  is a disk dump required? (Untested.)
- Whether a thin `NanoTabICLv2`→sklearn-predict shim is worth building to unlock a v2-prior point in the
  S8 harness, or if that effort is better spent elsewhere.

## Sources
- [TabICLv2 paper (HTML v1)](https://arxiv.org/html/2602.11139v1) — v1-prior-on-v2-arch "fails / val loss degrades second half"; new prior = largest ablation effect (Fig. 10); curriculum 500K/40K/10K steps, ~35M datasets.
- [emergentmind: TabICLv2](https://www.emergentmind.com/papers/2602.11139) — secondary summary quoting ">200 Elo" prior gain and "substituting the old prior breaks the architecture".
- [soda-inria/nanotabicl](https://github.com/soda-inria/nanotabicl) — v2 nanoprior + model, **no loop / no sklearn iface**; simplifications vs real v2 prior listed.
- Local `external/tabicl/src/tabicl/prior/_prior_config.py` + `_dataset.py` — mix_scm composition (mix_probs 0.7/0.3, Reg2Cls).
- Local `external/nanotabicl/prior.py` — `rand_dataset_filtered` (ExtraTrees OOB p<0.05), function family.
- Local `tabicl_train/train_small.py` — current sweep path uses `--prior_type mix_scm --prior_device cpu`.
</content>
</invoke>
