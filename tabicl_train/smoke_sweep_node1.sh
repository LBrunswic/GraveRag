#!/usr/bin/env bash
# Sprint-9a sweep SMOKE validator on node1 — cheap pre-flight before the full launch.
#
# For each size in tabicl_train/sweep_sizes.sh it runs a SHORT training burst
# (SMOKE_STEPS, default 25) to:
#   - confirm the model BUILDS and reports the EXACT expected param count,
#   - confirm it FITS in 24 GB (peak VRAM via a background nvidia-smi sampler),
#   - measure s/step (tqdm smoothed rate) -> ETA for the full 3000-step run.
# MLflow is DISABLED here (URI unset) so there are NO smoke runs to clean up.
# Smoke checkpoints go to a throwaway dir that this script deletes at the end.
#
# Run:  ssh node1 'cd ~/TabCL && bash tabicl_train/smoke_sweep_node1.sh'
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tabcl
cd ~/TabCL
unset MLFLOW_TRACKING_URI   # no MLflow runs during smoke
export WANDB_MODE=offline WANDB_DISABLED=true

SMOKE_STEPS="${SMOKE_STEPS:-25}"
FULL_STEPS="${FULL_STEPS:-3000}"
SMOKE_ROOT="${SMOKE_ROOT:-tabicl_train/checkpoints/sweep_smoke}"
rm -rf "$SMOKE_ROOT"; mkdir -p "$SMOKE_ROOT"

source tabicl_train/sweep_sizes.sh   # SIZES=(...)

echo "[smoke] gpu=$(python -c 'import torch;print(torch.cuda.get_device_name(0))') steps=$SMOKE_STEPS"
printf '%-12s %12s %12s %10s %12s %12s\n' TAG EXPECT_PARAMS BUILT_PARAMS PEAK_MiB S_PER_STEP ETA_3000_min

for entry in "${SIZES[@]}"; do
  IFS='|' read -r tag params knobs <<< "$entry"
  log="$SMOKE_ROOT/$tag.log"; vram="$SMOKE_ROOT/$tag.vram"
  : > "$vram"

  # Background VRAM sampler (0.3s) — empty_cache() runs each step so sample fast.
  ( while true; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$vram" 2>/dev/null
      sleep 0.3
    done ) &
  sampler=$!

  # shellcheck disable=SC2086
  python tabicl_train/train_small.py \
      --checkpoint_dir "$SMOKE_ROOT/$tag" \
      --max_steps "$SMOKE_STEPS" \
      --save_temp_every 9999 --save_perm_every 9999 \
      $knobs > "$log" 2>&1
  rc=$?

  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null

  if [ "$rc" -ne 0 ]; then
    printf '%-12s %12s %12s %10s %12s %12s\n' "$tag" "$params" "BUILD/RUN_FAIL(rc=$rc)" "-" "-" "-"
    echo "[smoke] $tag FAILED rc=$rc — tail of log:"; tail -n 15 "$log"
    continue
  fi

  built=$(grep -oE 'Model has [0-9]+ parameters' "$log" | grep -oE '[0-9]+' | head -1)
  peak=$(sort -n "$vram" | tail -1)
  # tqdm smoothed rate (handle both 's/it' and 'it/s'); CR-split the progress bar.
  rate_line=$(tr '\r' '\n' < "$log" | grep -oE '[0-9.]+(s/it|it/s)' | tail -1)
  read -r sps eta < <(python - "$rate_line" "$FULL_STEPS" <<'PY'
import sys
rate, full = sys.argv[1], int(sys.argv[2])
sps = float('nan')
if rate.endswith('s/it'):
    sps = float(rate[:-4])
elif rate.endswith('it/s'):
    v = float(rate[:-4]); sps = 1.0/v if v else float('nan')
eta_min = sps*full/60.0 if sps==sps else float('nan')
print(f"{sps:.3f} {eta_min:.1f}")
PY
)
  ok="OK"; [ "$built" = "$params" ] || ok="MISMATCH"
  printf '%-12s %12s %12s(%s) %10s %12s %12s\n' "$tag" "$params" "$built" "$ok" "$peak" "$sps" "$eta"
done

echo "[smoke] cleaning up smoke checkpoints: $SMOKE_ROOT"
rm -rf "$SMOKE_ROOT"
echo "[smoke] done."
