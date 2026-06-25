#!/usr/bin/env bash
# S17 Stage B — tiered phrasing-robustness benchmark driver (single-pass + agentic).
#
# Runs the QA reward over ALL 750 tiered items (5 phrasing tiers x 150 base) TWICE:
#   1. single-pass  : retrieve via the live server's /retrieve + generate LOCALLY
#                     (--gen-local, the S15 parity backend; reuses the loaded index,
#                      no double GPU load).
#   2. agentic      : iterative retrieve+refine (rag.chat.agent), each query retrieving
#                     via the live /retrieve, up to MAX_ITERS rounds.
# Both log to the MLflow experiment `tabcl-qa-eval` with phrasing_tier + backend tags
# (handled inside eval/qa/score.py). Everything is tee'd to _bench_s17.log.
#
# DESIGNED FOR DETACHED USE ON node1 (RTX 4090, laptop stays cool):
#   ssh node1
#   cd ~/TabCL
#   nohup bash eval/qa/run_tiered_bench.sh > eval/qa/results/_bench_s17.nohup 2>&1 &
#
# Override any of these via env, e.g.  LIMIT=20 bash eval/qa/run_tiered_bench.sh
set -uo pipefail

# ----- repo root (this script lives at <repo>/eval/qa/) ---------------------- #
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO"

# ----- parameters (env-overridable) ----------------------------------------- #
ENDPOINT="${ENDPOINT:-http://127.0.0.1:8000}"
MODEL="${MODEL:-llama3:latest}"
DATA="${DATA:-eval/qa/dataset_tiered.jsonl}"
K="${K:-8}"
MAX_ITERS="${MAX_ITERS:-3}"
DEVICE="${DEVICE:-cuda}"
LIMIT="${LIMIT:-}"                                   # empty = all 750
RESULTS="${RESULTS:-eval/qa/results}"
SP_DIR="${SP_DIR:-$RESULTS/tiered_singlepass}"
AG_DIR="${AG_DIR:-$RESULTS/tiered_agentic}"
SP_RUN="${SP_RUN:-qa-eval--llama3_8b--tiered-singlepass}"
AG_RUN="${AG_RUN:-qa-eval--llama3_8b--tiered-agentic}"
LOG="${LOG:-$RESULTS/_bench_s17.log}"
CONDA_SH="${CONDA_SH:-/home/maxbrain/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-tabcl}"

# pass --mlflow only when a tracking URI is configured (score.py no-ops otherwise)
MLFLOW_FLAG=""
[ -n "${MLFLOW_TRACKING_URI:-}" ] && MLFLOW_FLAG="--mlflow"
LIMIT_FLAG=""
[ -n "$LIMIT" ] && LIMIT_FLAG="--limit $LIMIT"

# ----- conda env ------------------------------------------------------------- #
if [ -f "$CONDA_SH" ]; then
  # shellcheck disable=SC1090
  source "$CONDA_SH" && conda activate "$CONDA_ENV"
fi

mkdir -p "$SP_DIR" "$AG_DIR" "$(dirname "$LOG")"

{
  echo "=================================================================="
  echo "S17 tiered phrasing-robustness benchmark  ($(date -Is))"
  echo "  host=$(uname -n)  repo=$REPO"
  echo "  endpoint=$ENDPOINT  model=$MODEL  k=$K  device=$DEVICE"
  echo "  data=$DATA  limit=${LIMIT:-ALL}  max_iters=$MAX_ITERS"
  echo "  mlflow=${MLFLOW_TRACKING_URI:-<unset>} flag='${MLFLOW_FLAG:-none}'"
  echo "=================================================================="

  # --- 1. single-pass (gen-local parity backend) ---------------------------- #
  echo ">>> [1/2] SINGLE-PASS (gen-local) -> $SP_DIR  run=$SP_RUN  $(date -Is)"
  python eval/qa/score.py \
    --data "$DATA" --endpoint "$ENDPOINT" --gen-local \
    --model "$MODEL" --k "$K" --device "$DEVICE" \
    --out-dir "$SP_DIR" --run-name "$SP_RUN" $MLFLOW_FLAG $LIMIT_FLAG
  RC_SP=$?
  echo ">>> single-pass rc=$RC_SP  $(date -Is)"

  # --- 2. agentic (iterative retrieve+refine) ------------------------------- #
  echo ">>> [2/2] AGENTIC (max_iters=$MAX_ITERS) -> $AG_DIR  run=$AG_RUN  $(date -Is)"
  python eval/qa/score.py \
    --data "$DATA" --backend agent --endpoint "$ENDPOINT" --max-iters "$MAX_ITERS" \
    --model "$MODEL" --k "$K" --device "$DEVICE" \
    --out-dir "$AG_DIR" --run-name "$AG_RUN" $MLFLOW_FLAG $LIMIT_FLAG
  RC_AG=$?
  echo ">>> agentic rc=$RC_AG  $(date -Is)"

  echo "=================================================================="
  echo "DONE  single-pass rc=$RC_SP  agentic rc=$RC_AG  $(date -Is)"
  echo "  single-pass summary : $SP_DIR/summary.json"
  echo "  agentic summary     : $AG_DIR/summary.json"
  echo "=================================================================="
} 2>&1 | tee -a "$LOG"
