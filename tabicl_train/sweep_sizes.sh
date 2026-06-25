#!/usr/bin/env bash
# Sprint-9a model-size sweep definitions (single source of truth).
#
# FOUR trained sizes spanning ~0.5M -> ~20M params, varying ONLY the architecture
# knobs (embed_dim / *_num_blocks / *_nhead / row_num_cls / ff_factor). EVERYTHING
# else is held identical to the step-3000 config in tabicl_train/config.md
# (mix_scm prior, max_steps 3000, batch_size 32, micro_batch_size 2, max_seq_len 1024,
#  max_classes 10, lr 1e-4 cosine_warmup warmup 0.1, seeds 42, col_feature_group=False).
# => model size is the ONLY varied axis. The released ~27.6M weights (no training) are
# the upper anchor.
#
# Param counts are EXACT (verified with tabicl_train/count_params.py, which builds the
# identical model_config incl. col_feature_group=False):
#   tiny  : 32-d,  col2/row2/icl3,  c4/r4/i4 ->    535,194 params (~0.535M)
#   small : 64-d,  col2/row2/icl3,  c4/r4/i4 ->  2,019,690 params (~2.020M)
#   mid   : 96-d,  col2/row2/icl6,  c4/r4/i6 ->  8,093,914 params (~8.094M)
#   large : 128-d, col2/row2/icl9,  c4/r4/i4 -> 20,756,106 params (~20.756M)
#
# AUDIT A2 (2026-06-24): p2019690 is the NEW on-recipe sibling at ~2.5M. The original
# curve used the off-recipe ~2.57M step-3000.ckpt (produced by the standalone S2
# `python -m tabicl.train` run, NOT this sweep driver), which sat ABOVE p8093914 and
# created an artificial "dip". p2019690 (embed_dim 64, between the 32->icl3 and
# 96->icl6 points) is produced by THIS pipeline so the 4 points {0.535M, 2.02M, 8.09M,
# 20.76M} all share one recipe and monotonicity can be judged cleanly. It deliberately
# does NOT reproduce step-3000's exact 2,571,882 (that is embed_dim 64 / icl4); the
# convention here is the lower icl3 (lands in the requested 2.0-2.6M window, distinct).
#
# NOTE: re-running run_sweep_node1.sh with THIS file retrains ALL four (overwriting
# good checkpoints). To retrain just one size on-recipe, point the driver at a
# one-entry file:  SWEEP_SIZES_FILE=tabicl_train/sweep_sizes_p2019690.sh bash run_sweep_node1.sh
#
# Each entry:  tag|exact_params|extra-knobs-passed-to-train_small.py
SIZES=(
  "p535194|535194|--embed_dim 32 --col_num_blocks 2 --col_nhead 4 --col_num_inds 64 --row_num_blocks 2 --row_nhead 4 --row_num_cls 4 --icl_num_blocks 3 --icl_nhead 4 --ff_factor 2"
  "p2019690|2019690|--embed_dim 64 --col_num_blocks 2 --col_nhead 4 --col_num_inds 64 --row_num_blocks 2 --row_nhead 4 --row_num_cls 4 --icl_num_blocks 3 --icl_nhead 4 --ff_factor 2"
  "p8093914|8093914|--embed_dim 96 --col_num_blocks 2 --col_nhead 4 --col_num_inds 64 --row_num_blocks 2 --row_nhead 4 --row_num_cls 4 --icl_num_blocks 6 --icl_nhead 6 --ff_factor 2"
  "p20756106|20756106|--embed_dim 128 --col_num_blocks 2 --col_nhead 4 --col_num_inds 64 --row_num_blocks 2 --row_nhead 4 --row_num_cls 4 --icl_num_blocks 9 --icl_nhead 4 --ff_factor 2"
)
