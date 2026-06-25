#!/usr/bin/env bash
# Sprint-9a model-size sweep — sequential full trainer on node1 (RTX 4090 24 GB).
#
# Trains each size in tabicl_train/sweep_sizes.sh one after another, each with:
#   - its own checkpoint dir  tabicl_train/checkpoints/sweep/<tag>/
#   - its own MLflow run       (experiment tabcl-size-sweep, run name sweep-<params>)
#   - per-size done/failed markers + a final .sweep_all_done marker.
# Robust: a size that fails does NOT stop the sweep (continues to the next).
#
# Launch detached:
#   ssh node1 'cd ~/TabCL && nohup bash tabicl_train/run_sweep_node1.sh \
#        > tabicl_train/sweep.log 2>&1 & echo $! > tabicl_train/sweep.pid'
#
# Env overrides (defaults shown): SWEEP_MAX_STEPS=3000  SWEEP_EXPERIMENT=tabcl-size-sweep
#   SWEEP_CKPT_ROOT=tabicl_train/checkpoints/sweep  SWEEP_RUN_PREFIX=sweep
#   SWEEP_SIZES_FILE=tabicl_train/sweep_sizes.sh  (point at a one-entry file to
#     retrain a SINGLE size on-recipe without touching the others, e.g.
#     SWEEP_SIZES_FILE=tabicl_train/sweep_sizes_p2019690.sh)
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tabcl
cd ~/TabCL

export WANDB_MODE=offline WANDB_DISABLED=true
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true

SWEEP_MAX_STEPS="${SWEEP_MAX_STEPS:-3000}"
SWEEP_EXPERIMENT="${SWEEP_EXPERIMENT:-tabcl-size-sweep}"
SWEEP_CKPT_ROOT="${SWEEP_CKPT_ROOT:-tabicl_train/checkpoints/sweep}"
SWEEP_RUN_PREFIX="${SWEEP_RUN_PREFIX:-sweep}"

source "${SWEEP_SIZES_FILE:-tabicl_train/sweep_sizes.sh}"   # provides SIZES=(...)

MARKERS="$SWEEP_CKPT_ROOT/.markers"
mkdir -p "$MARKERS"
rm -f "$SWEEP_CKPT_ROOT/.sweep_all_done"

ts() { date -u '+%Y-%m-%d %H:%M:%SZ'; }
echo "[sweep] $(ts) START steps=$SWEEP_MAX_STEPS exp=$SWEEP_EXPERIMENT root=$SWEEP_CKPT_ROOT"
echo "[sweep] gpu=$(python -c 'import torch;print(torch.cuda.get_device_name(0))') sizes=${#SIZES[@]}"

ndone=0; nfail=0
for entry in "${SIZES[@]}"; do
  IFS='|' read -r tag params knobs <<< "$entry"
  ckdir="$SWEEP_CKPT_ROOT/$tag"
  mkdir -p "$ckdir"
  rm -f "$MARKERS/$tag.done" "$MARKERS/$tag.failed"
  export MLFLOW_EXPERIMENT="$SWEEP_EXPERIMENT"
  export MLFLOW_RUN_NAME="${SWEEP_RUN_PREFIX}-${params}"

  echo "[sweep] $(ts) === $tag (${params} params) START ==="
  echo "[sweep] knobs: $knobs"
  # shellcheck disable=SC2086
  if python tabicl_train/train_small.py \
        --checkpoint_dir "$ckdir" \
        --max_steps "$SWEEP_MAX_STEPS" \
        $knobs ; then
    touch "$MARKERS/$tag.done"; ndone=$((ndone+1))
    echo "[sweep] $(ts) === $tag DONE ==="
  else
    rc=$?
    touch "$MARKERS/$tag.failed"; nfail=$((nfail+1))
    echo "[sweep] $(ts) === $tag FAILED rc=$rc (continuing) ==="
  fi
done

touch "$SWEEP_CKPT_ROOT/.sweep_all_done"
echo "[sweep] $(ts) ALL DONE: $ndone done, $nfail failed (of ${#SIZES[@]})"
