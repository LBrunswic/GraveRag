---
topic: "Per-row embedding extraction (column-then-row CLS hook) + minimal from-scratch TabICLv2-family training on one 16GB GPU"
expert: tabicl-expert
date: 2026-06-22
sources:
  - "Local clone: /home/maxbrain/TabCL/external/tabicl (v2.1.1, commit 8f665ed, train/prior modules dated 2026-06-09)"
  - "Local clone: /home/maxbrain/TabCL/external/nanotabicl (model.py + prior.py, nanoprior added 2026-06-10)"
  - "Local clone: /home/maxbrain/TabCL/external/nanoTabPFN (model.py + train.py)"
  - "arXiv 2511.14276 v2 — Comparing Task-Agnostic Embedding Models for Tabular Data"
  - "arXiv 2602.11139 — TabICLv2 (paper + HTML)"
  - "Released checkpoint config inspected: tabicl-classifier-v2-20260212.ckpt (HF jingang/TabICL)"
confidence: high
---

# Per-row embeddings + minimal from-scratch training (TabICLv2 family)

## Key takeaways

- **The fixed-dim row embedding = the output of the `RowInteraction` stage, BEFORE the ICL transformer.**
  In the installed package it is the tensor returned by
  `tabicl._model.interaction.RowInteraction.forward` (built inside
  `tabicl._model.tabicl.TabICL.__init__` as `self.row_interactor`). Shape `(B, T, C*E)` where
  `C = row_num_cls = 4`, `E = embed_dim = 128` → **512-d** per row for the released v2 checkpoint.
  This is exactly the CLS aggregation: the last row block uses `q = CLS tokens, k/v = full row`, then
  `out_ln` + `flatten(-2)` (see `RowInteraction._aggregate_embeddings`, returns `cls_outputs.flatten(-2)`).
- **arXiv 2511.14276 cross-confirms it**: it extracts TabICL row embeddings from "the first stage, where
  a set transformer processes columns independently" followed by a transformer that "produces
  semantically rich representations via learnable [CLS] tokens", and states the **embedding dimension is
  512**. The paper gives NO layer/hook/code detail and does not discuss context-dependence — so the hook
  recipe below is ours, grounded in the source.
- **Hook point (real package):** after `clf.fit(...)`, register a forward hook on
  `clf.model_.row_interactor` and read its `output` (the 512-d-per-row tensor). `clf.model_` is the raw
  `TabICL` nn.Module. This is **private/unofficial API** (`_model`, `_sklearn` are underscore-prefixed;
  only `TabICLClassifier/Regressor/Forecaster/Unsupervised/Finetuned*` + `InferenceConfig` are public).
- **Embeddings are context-dependent, not comparable across tables.** The column embedder is
  `col_target_aware=True` (injects `y_train`) and standardizes using train-set statistics; rows attend to
  the training context. So the same physical row gets a different vector depending on the support set —
  index per-table with a frozen context set + fixed seeds (matches the seeded warning in `knowledge.md`).
- **NEW / corrects prior KB note:** the cloned `tabicl` repo **does ship a full single-GPU-capable training
  loop** — `python -m tabicl.train` (`tabicl/train/_run.py:Trainer`) + an on-the-fly synthetic generator
  `tabicl/prior/_dataset.py:PriorDataset` (`prior_type` ∈ `mlp_scm|tree_scm|mix_scm`). README states this is
  the **v1 pre-training code** (the *v2* prior/protocol — Muon optimizer, the improved synthetic engine — is
  "released upon publication"). It still instantiates the **v2 architecture class** `TabICL`, so it is a
  ready-made way to train a v2-architecture model on the v1 prior. This is a lower-effort path than gluing
  nanotabicl+nanoTabPFN, but uses the older prior.
- **nanotabicl = v2 architecture (`NanoTabICLv2`) + simplified v2 "nanoprior" (`prior.py`), NO loop.**
  nanoTabPFN provides a tiny single-GPU loop (`train.py:train`) but for the TabPFN arch + an HDF5 prior
  dump. Combining them needs glue (model call signature + a nanoprior-backed dataloader). The
  "speedrun" loop is github.com/borawhocodess/modded-nanotabpfn (referenced by nanotabicl's README).
- **Sizes (measured locally):** released v2 config ≈ **27.6M params** (512-d row emb); a proposed small
  config (`embed_dim=64`, col 2 / row 2 / icl 4 blocks) ≈ **2.6M params** (256-d row emb). Full v2
  pretraining is **24.5 H100-80GB-GPU-days** (stage1 ~20 + stage2 ~2.5 + stage3 ~2) — out of scope; our
  goal is an explicitly weaker hours-scale demo model.

## Details

### 1. Exact embedding location and how to extract it

Forward path (`tabicl/_model/tabicl.py`, `_inference_forward` lines ~407-420 and `_train_forward`
lines ~333-345):
```
representations = self.row_interactor( self.col_embedder(X, y_train=..., ...), ... )  # (B, T, C*E) = (B, T, 512)
out             = self.icl_predictor(representations, y_train=..., ...)               # logits/quantiles
```
`representations` is the per-row embedding. It is produced in
`tabicl/_model/interaction.py:RowInteraction._aggregate_embeddings`:
- run all but the last block over `(B, T, H+C, E)`;
- last block: `q = embeddings[..., :num_cls, :]` (the CLS tokens), `k=v=embeddings` (full row + RoPE);
- `cls_outputs = self.out_ln(cls_outputs)`; `return cls_outputs.flatten(-2)` → `(B, T, C*E)`.

`T = train_size + n_test` rows; test-row embeddings are `representations[:, train_size:]`.

**Recommended hook (private API, pin tabicl==2.1.1):**
```python
from tabicl import TabICLClassifier
clf = TabICLClassifier(n_estimators=1, random_state=0)   # n_estimators=1 -> single deterministic forward
clf.fit(X_ctx, y_ctx)
emb = {}
h = clf.model_.row_interactor.register_forward_hook(lambda m, i, o: emb.__setitem__("row", o.detach()))
clf.predict(X_query)                                     # fires the hook
h.remove()
row_emb = emb["row"]            # (B, T, 512); query rows = row_emb[:, len(y_ctx):]
```
Caveats / gotchas:
- **Ensembling & chunking.** `predict()` runs `n_estimators` members (different feature shuffles /
  preprocessings) and the `InferenceManager` (`row_interactor.inference_mgr`) can chunk rows, so the hook
  may fire multiple times. Use `n_estimators=1` and a fixed `random_state`, or call `clf.model_` directly
  on your own preprocessed tensor in `eval()` mode, to get one clean tensor.
- **Private API.** `clf.model_` is a documented *fitted attribute* (`model_ : TabICL`) but `TabICL` /
  `RowInteraction` themselves are internal (`_model`). Isolate behind an adapter; re-verify after upgrades.
- **Related but NOT identical:** `TabICL.forward_with_cache(..., store_cache=True, cache_mode="repr")`
  stashes `model_._cache.row_repr = representations[:, :train_size]`, but only AFTER
  `icl_predictor.prepare_repr_cache(...)` bakes `y_train` in — so it is the *ICL-prepared* repr, not the raw
  512-d row embedding. The hook on `row_interactor` is the correct raw embedding.

**nanotabicl equivalent** (`external/nanotabicl/model.py:NanoTabICLv2.forward`): the row embedding is the
line `emb = self.row_ln(emb).flatten(-2, -1)` (~line 51), of dim `icl_dim = embed_dim * n_cls_cols`
(=512 at defaults `embed_dim=128, n_cls_cols=4`), produced right after `row_blocks` and BEFORE
`y_embed_icl` is added and before `icl_blocks`. Easiest capture: edit `forward` to also return it, or hook
`model.row_blocks[-1]` and apply `row_ln`+flatten yourself.

### 1b. UPDATE 2026-06-22 — we actually RAN Path A (verified end-to-end)

Executed the small config on the RTX 4090 Laptop. Deliverables: `tabicl_train/train_small.py`
(runner + `SmallTrainer` subclass), `tabicl_train/config.md`, `tabicl_train/README.md`, and
`serve/tabicl_predict.py` (`TabICLPredictor`).

- **Step-1 failure out of the box + fix.** `python -m tabicl.train` with `tabicl==2.1.1` defaults raises
  `AssertionError: d is not supported when feature grouping is enabled.` on the first batch. Cause:
  `Trainer.build_model` doesn't set `col_feature_group`, so TabICL uses its v2 default `"same"` (grouping
  ON), while `run_micro_batch` passes `d` (`embedding.py:457` asserts `d is None` when grouping). **Fix:**
  subclass `Trainer`, set `col_feature_group=False` in `model_config` (→ `in_linear=Linear(1,embed_dim)`,
  v1-style variable-feature path). Saved into the ckpt `config`; `TabICLClassifier(model_path=...)` then
  rebuilds the matching arch. Differs from released weights (which use `"same"`).
- **Params:** 2,571,882 (matches ~2.6M estimate; grouping-off is marginally smaller than grouping-on 2,572,010).
- **Install:** `pip install "tabicl[pretrain]"` pulled `xgboost==3.2.0` (v1 prior) + `wandb==0.27.2`
  (+ gitpython/gitdb/smmap/protobuf/platformdirs/sentry-sdk/nvidia-nccl-cu12); `transformers` already present.
- **Step time / wall-clock (fp16+amp):** batch_size 64 → ~5.0 s/step (32 micro-batches, too slow);
  **batch_size 32 → ~2.4 s/step avg** (high variance ~1.2-2.7; per-step `max_seq_len 1024` × O(T²) ICL);
  3000 steps ≈ **~2 h** (a 12-step probe under-estimated at ~2.1 s/step); VRAM ≈3.7 GB.
- **CPU prior NOT the bottleneck** (corrects §2 hypothesis): `DataLoader(num_workers=1, prefetch_factor=4)`
  overlaps `mix_scm` gen with the GPU step (`prior_time` often 0). GPU forward/backward dominates → keep
  `--prior_device cpu`; disk dump / `--prior_device cuda` unnecessary at this batch size.
- **Learning + predict validation:** synthetic `accuracy` rises and `ce` falls from ~2.3 within ~50 steps.
  `serve/tabicl_predict.py` validated: released weights load (embed_dim 128, grouping `same`) → iris acc
  **0.983**; our 50-step smoke ckpt loads (embed_dim 64, grouping `False`) but predicts at chance (0.333) —
  too few steps. Re-evaluate a fuller ckpt from the 3000-step run.

### 2. Training our own — two concrete paths

**Path A (lowest effort, recommended first): the shipped v1 trainer on the v2 architecture.**
- Entry point `python -m tabicl.train` → `tabicl/train/_run.py:Trainer` (DDP-aware but works with
  `--nproc_per_node=1`), config in `tabicl/train/_train_config.py:build_parser`.
- Loss = cross-entropy on test rows (`run_micro_batch`), AdamW + `cosine_warmup`
  (`tabicl/train/_optim.py:get_scheduler`), AMP (`--dtype float16`), gradient accumulation via
  `--micro_batch_size`, gradient clipping, periodic checkpoints. Synthetic data on the fly via
  `PriorDataset(prior_type="mix_scm", device="cpu")` or pre-generated to disk via
  `python -m tabicl.prior` / `tabicl/prior/_genload.py:LoadPriorDataset` (`--prior_dir`).
- Needs `pip install tabicl[pretrain]` (adds `wandb`; set `--wandb_log False` or `--wandb_mode offline`).
- Reference defaults come from `scripts/train_stage1.sh` (released full-size: embed_dim 128, col/row 3,
  icl 12, batch_size 512, micro_batch_size 4, lr 1e-4, max_steps 100000, max_seq_len 1024).

**Proposed SMALL config that fits 16GB and runs in hours (explicitly weaker than released weights):**
```bash
python -m tabicl.train \
  --device cuda --dtype float16 --amp True \
  --embed_dim 64 --col_num_blocks 2 --col_nhead 4 --col_num_inds 64 \
  --row_num_blocks 2 --row_nhead 4 --row_num_cls 4 \
  --icl_num_blocks 4 --icl_nhead 4 --ff_factor 2 \
  --prior_type mix_scm --prior_device cpu \
  --min_features 2 --max_features 50 --max_classes 10 \
  --max_seq_len 1024 --min_train_size 0.1 --max_train_size 0.9 \
  --batch_size 64 --micro_batch_size 2 \
  --lr 1e-4 --scheduler cosine_warmup --warmup_proportion 0.1 --gradient_clipping 1.0 \
  --max_steps 15000 --wandb_log False \
  --checkpoint_dir ./ckpts_small --save_temp_every 200 --save_perm_every 2000
```
- This model ≈ **2.6M params**, 256-d row embedding. VRAM is comfortable at micro_batch_size 2,
  seq_len ≤1024 (ICL attention is O(T²); col/row attention is over `H+C≈53` tokens).
- **The real bottleneck on a laptop is CPU prior generation**, not GPU. Mitigate by pre-generating a dump
  to disk first (`tabicl/prior/_genload.py`, `n_jobs=-1`) then training with `--prior_dir`, or set
  `--prior_device cuda` for small batches. Budget: order of a few hours for ~10-20k steps; expect a usable
  demo classifier, well below released-weights accuracy.

**Path B (closest to the *v2* prior): nanotabicl model + nanoprior + adapted nanoTabPFN loop.**
- Model: `external/nanotabicl/model.py:NanoTabICLv2` (small variant from its README:
  `embed_dim=96, col/row 2 blocks, icl 4 blocks, heads=4`). Signature `model(x, y)` with
  `x=(B, n_train+n_test, n_cols)`, `y=(B, n_train)`.
- Data: `external/nanotabicl/prior.py` nanoprior (`rand_dataset_filtered` etc., graph/SCM + ExtraTrees
  filtering) — the simplified-but-faithful **v2** prior. You must write a dataloader that samples batches
  and a train/test split index.
- Loop: adapt `external/nanoTabPFN/train.py:train` (schedulefree AdamW, `CrossEntropyLoss`, clip-grad,
  periodic sklearn eval). Glue needed: replace the TabPFN model call
  `model((x,y), train_test_split_index=...)` with `NanoTabICLv2(x, y)`, and replace `PriorDumpDataLoader`
  (HDF5 TabPFN dump) with a nanoprior-backed loader. Or start from the "speedrun"
  github.com/borawhocodess/modded-nanotabpfn for a faster loop.
- Use this when you specifically want the v2-prior flavour; otherwise Path A is faster to stand up.

### 3. Verified architecture / numbers
- Released `tabicl-classifier-v2-20260212.ckpt` config (inspected): `max_classes=10, num_quantiles=999,
  embed_dim=128, col_num_blocks=3, col_nhead=8, col_num_inds=128, col_feature_group='same',
  col_feature_group_size=3, col_target_aware=True, col_ssmax='qassmax-mlp-elementwise', row_num_blocks=3,
  row_nhead=8, row_num_cls=4, row_rope_base=100000, row_rope_interleaved=False, icl_num_blocks=12,
  icl_nhead=8, ff_factor=2, norm_first=True, bias_free_ln=False`. → **row emb dim = 128*4 = 512**.
- nanotabicl note: classification checkpoint uses LayerNorm **with** bias; regression checkpoint **without**.
- TabICLv2 pretraining: 24.5 H100-80GB-GPU-days total; v2 replaced AdamW with **Muon**; pretrained on
  datasets ~300–48K train rows and 2–100 columns (generalizes beyond). The shipped v1 trainer uses AdamW.

## Open questions
- Does `predict()` with `n_estimators>1` aggregate row embeddings in a defined way, or must we always force
  `n_estimators=1` / call `model_` directly for a canonical embedding? (Architecturally each member is a
  different feature-shuffle, so embeddings differ — needs an explicit averaging/selection policy decision.)
- Exact wall-clock for the proposed small config on the RTX 4090 Laptop (CPU prior-gen throughput unknown);
  needs a timed smoke run, including whether `--prior_device cuda` is faster for small batches.
- Whether nanoprior batches can be made fast enough for online training, or a disk-dump (like nanoTabPFN's
  HDF5) is required for Path B.
- Does the v1 `mix_scm` prior produce a model good enough for our demo/RAG re-ranking, or is the v2
  nanoprior materially better at this small scale? (Empirical, untested.)
- Best preprocessing to feed `clf.model_` directly for embedding extraction (reuse `tabicl._sklearn`
  preprocessing vs. simple standardization) — not yet pinned down.

## Sources
- [arXiv 2511.14276 (HTML v2) — Comparing Task-Agnostic Embedding Models for Tabular Data](https://arxiv.org/html/2511.14276v2) (TabICL row emb = 512, CLS over column-then-row stage; code: github.com/ContactSoftwareAI/TabEmbedBench)
- [arXiv 2602.11139 — TabICLv2 (HTML)](https://arxiv.org/html/2602.11139) (24.5 H100-80GB-GPU-days; Muon optimizer; synthetic engine)
- Local: `/home/maxbrain/TabCL/external/tabicl/src/tabicl/_model/interaction.py` (`RowInteraction`, `_aggregate_embeddings`)
- Local: `/home/maxbrain/TabCL/external/tabicl/src/tabicl/_model/tabicl.py` (`TabICL`, `row_interactor`, `_inference_forward`)
- Local: `/home/maxbrain/TabCL/external/tabicl/src/tabicl/_sklearn/classifier.py` (`model_`, checkpoint load)
- Local: `/home/maxbrain/TabCL/external/tabicl/src/tabicl/train/_run.py` + `_train_config.py` + `scripts/train_stage*.sh`
- Local: `/home/maxbrain/TabCL/external/tabicl/src/tabicl/prior/_dataset.py` (`PriorDataset`), `_genload.py`
- Local: `/home/maxbrain/TabCL/external/nanotabicl/model.py` (`NanoTabICLv2`) + `prior.py` (nanoprior)
- Local: `/home/maxbrain/TabCL/external/nanoTabPFN/train.py` (`train`, `PriorDumpDataLoader`) + `model.py`
- Released checkpoint: HF `jingang/TabICL` → `tabicl-classifier-v2-20260212.ckpt`
</content>
</invoke>
