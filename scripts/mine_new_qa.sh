#!/usr/bin/env bash
# Agentic-mine a per-dataset QA set for each real-data family onboarded on top of the
# synthetic corpus (fund_fee, entity, legal_clause, deal_point, glossary). For each:
#   1. python -m eval.qa.mine  (LLM proposes questions; gold extracted+verified from rows)
#   2. python -m eval.qa.add_source_extracts  (attach the grounded source text from LanceDB)
#   3. python -m eval.qa.mine --verify  (re-extract gold from rows + check corpus_hash)
#
# Run inside the `tabcl` conda env on the GPU host (node1). Idempotent.
# Tunables via env: TABCL_MINE_MODEL (default llama3:latest), MAXROWS, K, N.
set -uo pipefail
cd "$(dirname "$0")/.."

export HF_HOME="$PWD/.hfcache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TABCL_MINE_MODEL="${TABCL_MINE_MODEL:-llama3:latest}"
MAXROWS="${MAXROWS:-90}"; K="${K:-3}"; N="${N:-100}"
NObWARN='^\[ingest\] WARN'
mkdir -p eval/qa/datasets

# family : output-dataset-name
SPECS=("fund_fee:fund_fee" "entity:entity" "legal_clause:legal_clause" \
       "deal_point:deal_point" "glossary:glossary")

for spec in "${SPECS[@]}"; do
  fam="${spec%%:*}"; name="${spec##*:}"; out="eval/qa/datasets/${name}.jsonl"
  echo "================ mine ${fam} -> ${out}  (max_rows=${MAXROWS} k=${K} n=${N}) ================"
  python -m eval.qa.mine --family "$fam" --out "$out" \
      --max-rows "$MAXROWS" --k "$K" --n "$N" 2>&1 | grep -vE "$NObWARN" | grep -E '^\[mine\]'
  python -m eval.qa.add_source_extracts --dataset "$out" 2>&1 \
      | grep -vE "$NObWARN" | grep -E 'items=|unresolved|wrote|UNRESOLVED'
  python -m eval.qa.mine --verify --out "$out" 2>&1 | grep -vE "$NObWARN" | grep -E '^\[verify\]'
done

echo "================ DONE ================"
wc -l eval/qa/datasets/*.jsonl
