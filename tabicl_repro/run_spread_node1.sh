#!/usr/bin/env bash
# Launch the Sprint-8 zero-shot accuracy-spread benchmark on node1 (RTX 4090 24GB).
# Detached + logged; writes .spread_done / .spread_failed markers for polling.
#
#   ssh node1 'cd ~/TabCL && nohup bash tabicl_repro/run_spread_node1.sh > tabicl_repro/spread.log 2>&1 &'
#   # poll:  ssh node1 'tail -5 ~/TabCL/tabicl_repro/spread.log; ls ~/TabCL/tabicl_repro/.spread_*'
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tabcl
cd ~/TabCL
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
rm -f tabicl_repro/.spread_done tabicl_repro/.spread_failed
echo "[run_spread] $(date -u '+%Y-%m-%d %H:%M:%SZ') start on $(python -c 'import torch;print(torch.cuda.get_device_name(0))')"
if python tabicl_repro/run_spread_benchmark.py "$@"; then
  touch tabicl_repro/.spread_done
  echo "[run_spread] $(date -u '+%Y-%m-%d %H:%M:%SZ') DONE"
else
  rc=$?
  touch tabicl_repro/.spread_failed
  echo "[run_spread] $(date -u '+%Y-%m-%d %H:%M:%SZ') FAILED rc=$rc"
fi
