# tabicl_train — train a small TabICLv2 model from scratch

Train a **scaled-down** TabICLv2-architecture classifier from scratch on
synthetic data, and produce checkpoints the serving layer
(`serve/tabicl_predict.py`) can load. This is a **method demo**, not a
competitive model — see the caveat at the bottom.

## What this is (and isn't)

- It trains the real **v2 architecture** (`tabicl._model.tabicl.TabICL`) using
  the **shipped v1 pre-training loop** (`python -m tabicl.train`) and the v1
  **`mix_scm`** synthetic prior. The v2 prior + Muon-optimizer protocol is
  unreleased.
- Size: **~2.57M params** (vs ~27.6M for the released weights). Full v2
  pretraining is ~24.5 H100-80GB-GPU-days — out of scope. Ours runs in
  ~1.5-2 hours on one RTX 4090 Laptop.
- **For real accuracy use the released weights** (`checkpoint="released"` in the
  predict helper). Use this trained model only to demonstrate the
  train-from-scratch pipeline / for ablations.

## Files

| File | Purpose |
|---|---|
| `train_small.py` | Runner: bakes in the verified small config, fixes the `col_feature_group` gotcha, forwards everything else to the trainer. |
| `config.md` | The exact command, the gotcha, and measured step-time/wall-clock numbers. |
| `checkpoints/` | Output `step-<N>.ckpt` files (created on first run). |
| `train.log` | Log of the launched background run. |

## Train

```bash
source /home/maxbrain/miniconda3/etc/profile.d/conda.sh && conda activate tabcl

# bounded ~1.5-2 h run (default: batch_size 32, max_steps 3000)
python tabicl_train/train_small.py

# quick pipeline smoke test (~50 steps -> tabicl_train/checkpoints_smoke/)
python tabicl_train/train_small.py --smoke

# print the resolved trainer args without training
python tabicl_train/train_small.py --dry_run

# override any underlying trainer flag (forwarded + wins over the default)
python tabicl_train/train_small.py --max_steps 6000 --lr 2e-4
```

Run in the background and log to a file:

```bash
nohup python tabicl_train/train_small.py --max_steps 3000 \
    > tabicl_train/train.log 2>&1 &
echo $! > tabicl_train/train.pid
```

## Monitor

```bash
# is it alive?
kill -0 "$(cat tabicl_train/train.pid)" && echo running || echo stopped

# latest progress (tqdm uses \r, so translate it to newlines)
tr '\r' '\n' < tabicl_train/train.log | grep 'Step:' | tail -1

# checkpoints written so far
ls -t tabicl_train/checkpoints/

# GPU memory / util
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
```

The tqdm postfix reports `accuracy` and `ce` (cross-entropy) on the **synthetic
in-context tasks** — that is the learning signal. `accuracy` climbing well above
the multi-class chance level (and `ce` falling from ~2.3) means it is learning.
`prior_time` is usually ~0 because `mix_scm` generation is prefetched and hidden
behind the GPU step.

Checkpoints are saved as `step-<N>.ckpt`: a temporary one every
`--save_temp_every` (200) steps (only the last `--max_checkpoints`=5 kept) and a
permanent one every `--save_perm_every` (1000) steps.

## Use a checkpoint for prediction

The serving helper auto-discovers the latest checkpoint here and falls back to
released weights if none exists:

```python
from serve.tabicl_predict import TabICLPredictor
clf = TabICLPredictor(checkpoint="auto")   # latest tabicl_train/checkpoints, else released
clf.fit(X_context, y_context)
clf.predict(X_query)
```

## Caveats

- **Scaled-down demo.** ~2.57M params, v1 prior, ~3000 steps. Expect accuracy
  well below the released weights; on small transfer tasks (e.g. iris) an early
  checkpoint may sit near the chance floor until it has trained enough.
- **`col_feature_group=False`** (see `config.md`): required to make the shipped
  v1 loop run against v2 defaults; it differs from the released weights
  (`"same"`). Checkpoints record this so loading is automatic.
- **Private trainer internals.** Pinned to `tabicl==2.1.1`; re-verify
  `Trainer.build_model` / forward signatures after any upgrade.
- Full evaluation belongs in Sprint 5 (eval & ablation), not here.
