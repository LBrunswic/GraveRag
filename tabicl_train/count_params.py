#!/usr/bin/env python
"""Count trainable parameters of a TabICLv2-architecture model for a given knob set.

Builds ``tabicl._model.tabicl.TabICL`` with the SAME ``model_config`` that
``tabicl_train/train_small.py:SmallTrainer.build_model`` uses (notably
``col_feature_group=False`` and the trainer defaults dropout=0.0 / activation=gelu
/ norm_first=True), so the printed count is exactly what a real training run would
report. CPU-only, no GPU load — safe to run anywhere.

Used by the Sprint-9a size sweep to name checkpoints by their ACTUAL param count
before committing to a config.

Usage
-----
    python tabicl_train/count_params.py --embed_dim 32 --col_num_blocks 2 \
        --col_nhead 4 --col_num_inds 64 --row_num_blocks 2 --row_nhead 4 \
        --row_num_cls 4 --icl_num_blocks 4 --icl_nhead 4 --ff_factor 2

Prints a single line: ``PARAMS <n>`` plus a human-readable ``~X.XXM`` summary.
"""
from __future__ import annotations

import argparse
import sys

from tabicl._model.tabicl import TabICL

# Mirror train_small.py: the v1 loop passes per-table feature counts (`d`), which
# requires feature grouping OFF on the v2 architecture.
COL_FEATURE_GROUP = False


def build(args) -> TabICL:
    cfg = {
        "max_classes": args.max_classes,
        "embed_dim": args.embed_dim,
        "col_num_blocks": args.col_num_blocks,
        "col_nhead": args.col_nhead,
        "col_num_inds": args.col_num_inds,
        "col_feature_group": COL_FEATURE_GROUP,
        "row_num_blocks": args.row_num_blocks,
        "row_nhead": args.row_nhead,
        "row_num_cls": args.row_num_cls,
        "row_rope_base": args.row_rope_base,
        "icl_num_blocks": args.icl_num_blocks,
        "icl_nhead": args.icl_nhead,
        "ff_factor": args.ff_factor,
        "dropout": args.dropout,
        "activation": args.activation,
        "norm_first": args.norm_first,
    }
    return TabICL(**cfg)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max_classes", type=int, default=10)
    p.add_argument("--embed_dim", type=int, default=64)
    p.add_argument("--col_num_blocks", type=int, default=2)
    p.add_argument("--col_nhead", type=int, default=4)
    p.add_argument("--col_num_inds", type=int, default=64)
    p.add_argument("--row_num_blocks", type=int, default=2)
    p.add_argument("--row_nhead", type=int, default=4)
    p.add_argument("--row_num_cls", type=int, default=4)
    p.add_argument("--row_rope_base", type=int, default=100000)
    p.add_argument("--icl_num_blocks", type=int, default=4)
    p.add_argument("--icl_nhead", type=int, default=4)
    p.add_argument("--ff_factor", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--activation", type=str, default="gelu")
    p.add_argument("--norm_first", type=lambda s: s.lower() in ("1", "true", "yes"), default=True)
    args = p.parse_args(argv)

    try:
        model = build(args)
    except Exception as e:  # e.g. nhead not dividing a dim
        print(f"BUILD_ERROR {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    n = sum(prm.numel() for prm in model.parameters() if prm.requires_grad)
    icl_dim = args.embed_dim * args.row_num_cls
    print(f"PARAMS {n}  (~{n/1e6:.3f}M)  embed_dim={args.embed_dim} icl_dim={icl_dim} "
          f"col={args.col_num_blocks}/row={args.row_num_blocks}/icl={args.icl_num_blocks} "
          f"nhead c{args.col_nhead}/r{args.row_nhead}/i{args.icl_nhead} "
          f"row_cls={args.row_num_cls} ff={args.ff_factor}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
