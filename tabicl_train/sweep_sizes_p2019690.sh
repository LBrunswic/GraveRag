#!/usr/bin/env bash
# Audit A2 (2026-06-24): single-size, ON-RECIPE retrain of the ~2.5M point.
#
# Used as SWEEP_SIZES_FILE for run_sweep_node1.sh so this size is trained through the
# EXACT same pipeline as p535194 / p8093914 / p20756106 (mix_scm prior, max_steps 3000,
# batch_size 32, micro_batch_size 2, max_seq_len 1024, max_classes 10, lr 1e-4
# cosine_warmup warmup 0.1, seeds 42, fp16+amp, col_feature_group=False). It REPLACES
# the off-recipe ~2.57M step-3000.ckpt (which came from the standalone S2
# `python -m tabicl.train` run) on the size-scaling curve so monotonicity over
# {0.535M, 2.02M, 8.09M, 20.76M} can be judged from one recipe.
#
# embed_dim 64 sits between the 32->icl3 (p535194) and 96->icl6 (p8093914) points;
# icl3 lands 2,019,690 params (~2.02M, in the 2.0-2.6M window) and is deliberately
# distinct from step-3000's embed_dim-64/icl4 = 2,571,882. EXACT count verified with
# tabicl_train/count_params.py --embed_dim 64 ... --icl_num_blocks 3 -> 2019690.
SIZES=(
  "p2019690|2019690|--embed_dim 64 --col_num_blocks 2 --col_nhead 4 --col_num_inds 64 --row_num_blocks 2 --row_nhead 4 --row_num_cls 4 --icl_num_blocks 3 --icl_nhead 4 --ff_factor 2"
)
