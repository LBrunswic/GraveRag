# Training the Small Models

Full TabICLv2 pretraining is out of scope: the published recipe costs roughly
24.5 H100-80GB-GPU-days (a $\sim$500K + $\sim$40K + $\sim$10K dataset curriculum over
three stages with the Muon optimizer), and the v2 synthetic prior and training protocol
are **not released**. What *is* public is (a) the v2 architecture class
`tabicl._model.tabicl.TabICL`, and (b) the **v1** pretraining loop and `mix_scm`
synthetic prior shipped inside the same package. Our "train our own" line therefore
reuses the v1 trainer on the v2 architecture to produce explicitly scaled-down *method
demos* — useful for the size-scaling study (Section 5.3) but weaker than, and not a
substitute for, the released weights. Published benchmark numbers are reproduced with the
*released* checkpoints, never with these models.

Code: `tabicl_train/train_small.py` (runner + `SmallTrainer`), `tabicl_train/config.md`
(exact recipe), `tabicl_train/count_params.py`, `tabicl_train/sweep_sizes.sh`.

## 5.1 Reusing the v1 `mix_scm` trainer on the v2 architecture

`train_small.py` drives the shipped trainer **in-process**: it instantiates a
`SmallTrainer` (a subclass of `tabicl.train._run.Trainer`) that pairs the v1
`PriorDataset` with `prior_type=mix_scm` (a structural-causal-model synthetic generator)
and feeds batches to the v2 `TabICL` module. The prior is generated on-the-fly on CPU;
with `DataLoader(num_workers=1, prefetch_factor=4)` the generation overlaps the GPU step,
so for the $\sim$2.5M model the GPU forward/backward dominates wall-clock (for the tiny
0.5M model the CPU prior becomes the per-step bottleneck instead — see Section 5.3). Key
recipe values (full list in `tabicl_train/config.md`):

| Group | Setting |
|---|---|
| Prior | `mix_scm`, on-the-fly, `min_features 2`, `max_features 50`, `max_classes 10`, `max_seq_len 1024`, train fraction $0.1$–$0.9$ |
| Optimisation | `lr 1e-4`, `cosine_warmup` (warmup $0.1$), `gradient_clipping 1.0`, fp16 + AMP |
| Batching | `batch_size 32`, `micro_batch_size 2` |
| Budget | `max_steps 3000` ($\approx$2 h on the RTX 4090 Laptop, $\approx$3.7 GB VRAM) |
| Seeds | `np_seed 42`, `torch_seed 42` |

The checkpoint stores the full resolved `config` plus the model `state_dict`, so the
ckpt$\rightarrow$sklearn bridge (`serve/tabicl_predict.py`) can rebuild the exact
architecture and load it as a `TabICLClassifier(model_path=...)`.

**Honest caveat on the prior.** Keeping `mix_scm` is deliberate — it lets us reuse the
turnkey loop, the ckpt$\rightarrow$sklearn bridge, and MLflow, and makes model size the
only varied axis. But the TabICLv2 paper reports that the v1 prior *fails* the v2
architecture *at full scale* (validation loss degrades; the new v2 prior is the single
largest ablation effect). So the gap from our trained curve to the released anchor
conflates **size + steps + prior + data + scale**, not size alone. (See
`experts/tabicl/entries/nanoprior-vs-mixscm-small-scale--2026-06-23.md`.)

## 5.2 The `col_feature_group=False` fix

Out of the box, `python -m tabicl.train` with `tabicl==2.1.1` **fails on training step 1**:

```
AssertionError: d is not supported when feature grouping is enabled.
```

Root cause: the v1 `Trainer.build_model` does not expose `col_feature_group`, so the v2
`TabICL` inherits its default `"same"` (feature grouping ON). The v1 loop, however,
passes `d` — the per-table feature counts that let one batch mix tables of different
widths — and `ColEmbedding._train_forward` asserts `d is None` whenever grouping is
enabled (`external/tabicl/src/tabicl/_model/embedding.py:457`). Grouping and the
variable-width `d` path are mutually exclusive.

`SmallTrainer.build_model` (`tabicl_train/train_small.py:173-191`) mirrors the parent
exactly but injects `col_feature_group=False` into `model_config`, restoring the v1-style
variable-feature path: `in_linear` becomes `Linear(1, embed_dim)` and the per-table `d`
mask is honoured. The value is written into the checkpoint `config`, so
`TabICLClassifier(model_path=...)` rebuilds the matching (grouping-off) architecture
automatically. This is the one architectural difference from the released weights, which
use `"same"` grouping; our `count_params.py` confirms a released-shape, grouping-off
build still totals $\approx$27.55M, matching the $\sim$27.6M anchor.

## 5.3 The size sweep and the fixed-budget caveat

The size-scaling study (Section S9) trains four models that vary **only** the
architecture knobs (`embed_dim`, `*_num_blocks`, `*_nhead`) and hold **everything else
identical** to the standard small-model `config.md` recipe — same `mix_scm` prior, `max_steps 3000`,
`batch_size 32`, `micro_batch_size 2`, `max_seq_len 1024`, `max_classes 10`,
`lr 1e-4` cosine-warmup, seed 42, `col_feature_group=False`. The exact configs and
param counts live in `tabicl_train/sweep_sizes.sh`; counts are verified with
`count_params.py` (which mirrors `SmallTrainer.build_model`):

| Tag | `embed_dim` | col/row/icl blocks | row-emb dim | Params |
|---|---|---|---|---|
| tiny | 32 | 2 / 2 / 3 | 128 | 535,194 |
| small (`p2019690`) | 64 | 2 / 2 / 3 | 256 | 2,019,690 |
| mid | 96 | 2 / 2 / 6 | 384 | 8,093,914 |
| large | 128 | 2 / 2 / 9 | 512 | 20,756,106 |
| released (no training) | 128 | 3 / 3 / 12 | 512 | 27,552,250 |

**Compute is matched on steps, not FLOPs.** Every model gets exactly 3000 steps of the
same prior. Because per-step time is dominated by the CPU `mix_scm` generation at small
sizes, wall-clock is nearly size-insensitive (only VRAM grows: smoke peaks 1775 / 3229 /
4619 MiB on a 24 GB card), so all four models genuinely saw the *same* step/prior budget.
This matches compute on **steps, not FLOPs** — a caveat for reading the curve as a scaling
law — but within this fixed budget accuracy still rises **monotonically** with size.

Evaluated through the shared S8 36-dataset OpenML-CC18 harness (same seeds, same
`n_estimators=8`, same support/query splits; `weights_unchanged=True` asserted on all
540 runs), the held-out suite means are:

| Model | Params | Suite mean (ROC-AUC / bal-acc) | Mean min per-class recall |
|---|---|---|---|
| tiny | 0.535M | 0.473 | 0.100 |
| small | 2.02M | 0.552 | 0.166 |
| mid | 8.09M | 0.592 | 0.301 |
| large | 20.76M | 0.686 | 0.317 |
| released | 27.55M | 0.869 | 0.665 |

Accuracy **does** scale with model size at this toy scale and the effect is far above
seed noise (paired tiny$\rightarrow$large $+0.213 \approx 7\times$ SE, larger model wins
on 35/36 datasets; across-seed noise floor $\approx 0.013$). The curve is **strictly
monotone increasing** (0.473 $\rightarrow$ 0.552 $\rightarrow$ 0.592 $\rightarrow$ 0.686;
step diffs $+0.079 / +0.040 / +0.094$): every larger model beats the next-smaller one. An
earlier version of this sweep showed an apparent 8.09M dip, but that was traced to a single
**off-recipe checkpoint** — the old 2.57M point used `step-3000.ckpt`, trained by a different
pipeline than the rest of the sweep; replacing it with the on-recipe 2.02M sibling
(`p2019690`) removes the dip and the curve is monotone. Minority-class recall improves
monotonically too (0.100 $\rightarrow$ 0.317). The best trained model sits $0.183$ below the
released anchor, which (per Section 5.1) is a reference ceiling conflating size, steps, the v2
prior, and data scale — **not** the endpoint of the trained curve. Whether matching compute on
FLOPs (scaling steps with size) would steepen the curve, and whether the v2 nanoprior would
close the remaining gap at toy scale, both require new training runs.
