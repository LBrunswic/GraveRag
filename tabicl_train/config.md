# Small TabICLv2 training config (exact command + rationale)

This documents the exact training recipe baked into `train_small.py`. It trains
the **v2 architecture class** (`tabicl._model.tabicl.TabICL`) with the shipped
**v1** pre-training loop (`python -m tabicl.train`) and the **`mix_scm`**
synthetic prior. The v2 prior/protocol (Muon optimizer, improved synthetic
engine) is unreleased, so this is a scaled-down *method demo*, weaker than the
released weights.

## Exact command (what `train_small.py` runs)

`train_small.py` runs the trainer **in-process** through a `SmallTrainer`
subclass (see the gotcha below). The equivalent flag set it parses is:

```
--device cuda --dtype float16 --amp True \
--embed_dim 64 --col_num_blocks 2 --col_nhead 4 --col_num_inds 64 \
--row_num_blocks 2 --row_nhead 4 --row_num_cls 4 --row_rope_base 100000 \
--icl_num_blocks 4 --icl_nhead 4 --ff_factor 2 --norm_first True \
--prior_type mix_scm --prior_device cpu \
--min_features 2 --max_features 50 --max_classes 10 \
--max_seq_len 1024 --min_train_size 0.1 --max_train_size 0.9 --batch_size_per_gp 4 \
--batch_size 32 --micro_batch_size 2 \
--lr 1e-4 --scheduler cosine_warmup --warmup_proportion 0.1 --gradient_clipping 1.0 \
--max_steps 3000 --wandb_log False \
--save_temp_every 200 --save_perm_every 1000 --max_checkpoints 5 \
--np_seed 42 --torch_seed 42 \
--checkpoint_dir tabicl_train/checkpoints \
--col_feature_group False   # injected by SmallTrainer, NOT a CLI flag
```

Run it:

```bash
source /home/maxbrain/miniconda3/etc/profile.d/conda.sh && conda activate tabcl
python tabicl_train/train_small.py            # bounded ~1.5-2 h run
python tabicl_train/train_small.py --smoke     # ~50-step pipeline smoke test
python tabicl_train/train_small.py --dry_run   # print resolved args, exit
```

Model size: **~2.57M trainable params** (256-d row embedding = embed_dim 64 ×
row_num_cls 4). Released v2 is ~27.6M (512-d).

## Critical gotcha: `col_feature_group` (why we need `SmallTrainer`)

The shipped `tabicl.train._run.Trainer.build_model` does **not** expose
`col_feature_group`, so the model inherits TabICL's v2 default `"same"`
(feature grouping ON). But the same v1 loop passes `d` (per-table feature
counts) into the forward, and TabICL asserts:

```
AssertionError: d is not supported when feature grouping is enabled.
```

So `python -m tabicl.train` with the installed `tabicl==2.1.1` defaults
**fails on the first training step out of the box**. `train_small.py` fixes
this by subclassing `Trainer` and setting `col_feature_group=False` in
`model_config`, which restores the v1-style variable-feature path (`in_linear`
becomes `Linear(1, embed_dim)`). The value is saved into the checkpoint
`config`, so `TabICLClassifier(model_path=...)` rebuilds the matching
architecture automatically.

## Prior generation: CPU vs GPU (measured)

The KB hypothesised CPU prior-generation would be the bottleneck. **Measured on
the RTX 4090 Laptop it is not** — with `DataLoader(num_workers=1,
prefetch_factor=4)` the `mix_scm` generation overlaps with the GPU step, so the
reported `prior_time` is mostly hidden (often `0`). The GPU forward/backward
(`train_time`) dominates. Therefore we keep `--prior_device cpu` (frees VRAM for
the shared GPU). `--prior_device cuda` is available via pass-through but is not
needed and would consume extra VRAM. A disk dump (`python -m tabicl.prior` +
`--prior_dir`) is also unnecessary at this batch size.

## Step time / wall-clock (measured, RTX 4090 Laptop 16 GB, fp16+amp)

| batch_size | micro_batch | s/step | notes |
|---|---|---|---|
| 64 | 2 | ~5.0 | 32 micro-batches/step; too slow for a few-hour run |
| 32 | 2 | ~1.2-2.7 (≈2.4 avg) | 16 micro-batches/step; **chosen default** |

Step time has **high variance**: `--max_seq_len 1024` is sampled per step, and
ICL attention is O(T²), so steps that draw a long sequence are several× slower
than short ones. Over a real run the average settles around **~2.4 s/step**, so
batch_size 32 × 3000 steps ≈ **~2 hours** (within the "couple of hours" budget;
a short 12-step probe under-estimated this at ~2.1 s/step). VRAM ≈ 3.7 GB for
the model process (well under 16 GB; safe alongside another sprint).
`torch.cuda.empty_cache()` runs every step (trainer behaviour), adding minor
overhead. To shorten: lower `--max_steps`, or `--max_seq_len` (e.g. 512).

## Overriding

Any unrecognised flag is forwarded to the trainer's arg parser and overrides the
baked-in default, e.g.:

```bash
python tabicl_train/train_small.py --max_steps 6000 --batch_size 48 --lr 2e-4
```

See `python -m tabicl.train --help` for the full flag list.
