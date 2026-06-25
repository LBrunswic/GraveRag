#!/usr/bin/env bash
# Launch the small TabICLv2 from-scratch training run on node1 (the RTX 4090 24GB
# compute host; the laptop overheats under sustained GPU load — see node1 memory /
# tabicl_train/config.md). Detached, logged to train.log, checkpointed under
# tabicl_train/checkpoints/. Any args are forwarded to train_small.py.
#
#   ssh node1 'cd ~/TabCL && nohup bash tabicl_train/run_node1.sh > tabicl_train/train.log 2>&1 & echo $! > tabicl_train/train.pid'
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tabcl
cd ~/TabCL
export WANDB_MODE=offline WANDB_DISABLED=true
# MLflow tracking (Sprint 7): log to the node1-local server (bound to localhost).
# Start it first with `make mlflow`; if it is down, train_small.py's helper no-ops
# (training is NEVER blocked). Telemetry/egress disabled for airgapped operation.
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
export MLFLOW_EXPERIMENT="${MLFLOW_EXPERIMENT:-tabcl-train}"
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
mkdir -p tabicl_train/checkpoints
rm -f tabicl_train/.train_done tabicl_train/.train_failed
echo "[run_node1] $(date -u '+%Y-%m-%d %H:%M:%SZ') starting on $(python -c 'import torch;print(torch.cuda.get_device_name(0))')"
if python tabicl_train/train_small.py "$@"; then
  touch tabicl_train/.train_done
  echo "[run_node1] training finished OK"
else
  rc=$?
  touch tabicl_train/.train_failed
  echo "[run_node1] training FAILED rc=$rc"
fi
