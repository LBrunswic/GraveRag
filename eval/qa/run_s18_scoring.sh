#!/usr/bin/env bash
# S18.2 — score all 5 mined real-data QA sets (programmatic reward -> MLflow).
#
# HEADLINE = single-pass (the required gate): 5 distinct MLflow runs in tabcl-qa-eval.
# Then agentic (max_iters=3) secondary, IF time allows.
#
# Backend = gen-local (retrieve via the live server's /retrieve, generate locally with
# the current rag/chat code) — reuses the loaded rebuilt index (9953 rows), no double
# GPU load; mirrors run_tiered_bench.sh.
#
# Long-free-text sets (legal_clause, deal_point, glossary) get TABCL_CHAT_NUM_PREDICT=1024
# so long clause/definition golds are not truncated (env read at generate.py import time,
# so each dataset is a SEPARATE python process).
#
# DETACHED USE ON node1:
#   ssh node1; cd ~/TabCL
#   MLFLOW_TRACKING_URI=http://127.0.0.1:5000 nohup bash eval/qa/run_s18_scoring.sh \
#       > eval/qa/results/_s18_scoring.nohup 2>&1 &
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO"

ENDPOINT="${ENDPOINT:-http://127.0.0.1:8000}"
MODEL="${MODEL:-llama3:latest}"
K="${K:-8}"
DEVICE="${DEVICE:-cuda}"
MAX_ITERS="${MAX_ITERS:-3}"
LIMIT="${LIMIT:-}"
RESULTS="${RESULTS:-eval/qa/results/s18}"
LOG="${LOG:-$RESULTS/_s18_scoring.log}"
DATASETS="${DATASETS:-fund_fee entity legal_clause deal_point glossary}"
LONGTEXT=" legal_clause deal_point glossary "   # padded for substring match
DO_AGENTIC="${DO_AGENTIC:-1}"
CONDA_SH="${CONDA_SH:-/home/maxbrain/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-tabcl}"

MLFLOW_FLAG=""
[ -n "${MLFLOW_TRACKING_URI:-}" ] && MLFLOW_FLAG="--mlflow"
LIMIT_FLAG=""
[ -n "$LIMIT" ] && LIMIT_FLAG="--limit $LIMIT"

if [ -f "$CONDA_SH" ]; then
  # shellcheck disable=SC1090
  source "$CONDA_SH" && conda activate "$CONDA_ENV"
fi
mkdir -p "$RESULTS" "$(dirname "$LOG")"

np_for() {   # echo the num_predict cap for a dataset
  case "$LONGTEXT" in *" $1 "*) echo 1024 ;; *) echo 512 ;; esac
}

{
  echo "=================================================================="
  echo "S18.2 mined real-data QA scoring  ($(date -Is))"
  echo "  host=$(uname -n)  repo=$REPO"
  echo "  endpoint=$ENDPOINT  model=$MODEL  k=$K  device=$DEVICE  max_iters=$MAX_ITERS"
  echo "  datasets=[$DATASETS]  limit=${LIMIT:-ALL}  do_agentic=$DO_AGENTIC"
  echo "  mlflow=${MLFLOW_TRACKING_URI:-<unset>} flag='${MLFLOW_FLAG:-none}'"
  echo "=================================================================="

  # ---- 1. SINGLE-PASS (the required gate) -------------------------------- #
  echo ">>> PHASE singlepass START $(date -Is)"
  for ds in $DATASETS; do
    NP="$(np_for "$ds")"
    OUT="$RESULTS/${ds}__singlepass"
    RUN="qa-eval--llama3_8b--singlepass--${ds}"
    echo ">>> [singlepass] ds=$ds num_predict=$NP run=$RUN out=$OUT $(date -Is)"
    TABCL_CHAT_NUM_PREDICT="$NP" python eval/qa/score.py \
      --data "eval/qa/datasets/${ds}.jsonl" \
      --endpoint "$ENDPOINT" --gen-local \
      --model "$MODEL" --k "$K" --device "$DEVICE" \
      --out-dir "$OUT" --run-name "$RUN" $MLFLOW_FLAG $LIMIT_FLAG --quiet
    echo ">>> [singlepass] ds=$ds rc=$? $(date -Is)"
  done
  echo ">>> PHASE singlepass DONE $(date -Is)"

  # ---- 2. AGENTIC (secondary) ------------------------------------------- #
  if [ "$DO_AGENTIC" = "1" ]; then
    echo ">>> PHASE agentic START $(date -Is)"
    for ds in $DATASETS; do
      NP="$(np_for "$ds")"
      OUT="$RESULTS/${ds}__agentic"
      RUN="qa-eval--llama3_8b--agentic--${ds}"
      echo ">>> [agentic] ds=$ds num_predict=$NP run=$RUN out=$OUT $(date -Is)"
      TABCL_CHAT_NUM_PREDICT="$NP" python eval/qa/score.py \
        --data "eval/qa/datasets/${ds}.jsonl" \
        --backend agent --endpoint "$ENDPOINT" --max-iters "$MAX_ITERS" \
        --model "$MODEL" --k "$K" --device "$DEVICE" \
        --out-dir "$OUT" --run-name "$RUN" $MLFLOW_FLAG $LIMIT_FLAG --quiet
      echo ">>> [agentic] ds=$ds rc=$? $(date -Is)"
    done
    echo ">>> PHASE agentic DONE $(date -Is)"
  else
    echo ">>> PHASE agentic SKIPPED (DO_AGENTIC=$DO_AGENTIC) $(date -Is)"
  fi

  echo "=================================================================="
  echo ">>> ALL DONE $(date -Is)"
  echo "=================================================================="
} 2>&1 | tee -a "$LOG"
