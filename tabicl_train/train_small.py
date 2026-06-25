#!/usr/bin/env python
"""Train a small TabICLv2-architecture model from scratch on synthetic data.

Thin, opinionated runner around the shipped trainer
(``tabicl.train._run.Trainer`` + ``tabicl.prior._dataset.PriorDataset``,
``prior_type=mix_scm``). It bakes in the verified ~2.6M-parameter "small" config
(embed_dim 64, col 2 / row 2 / icl 4 blocks) so the run fits comfortably in
16 GB with AMP fp16, and forwards every flag to the real trainer's arg parser.

IMPORTANT — this trains the **v2 architecture class** (``tabicl._model.tabicl.TabICL``)
using the **v1** pre-training loop + ``mix_scm`` synthetic prior (the only ones
shipped publicly; the v2 prior/protocol with the Muon optimizer is unreleased).
The result is an explicitly scaled-down *method demo*, weaker than the released
weights. Reproduce published numbers with the RELEASED weights, not this model.

WHY A SUBCLASS (important gotcha): the shipped v1 ``Trainer.build_model`` does
NOT expose ``col_feature_group``, so it inherits TabICL's v2 default of
``"same"`` (feature grouping ON). But the v1 loop also passes ``d`` (per-table
feature counts), and TabICL asserts ``d is None`` whenever grouping is enabled
-> ``AssertionError: d is not supported when feature grouping is enabled``.
``SmallTrainer`` overrides ``build_model`` to set ``col_feature_group=False``,
restoring the v1-style variable-feature path. The saved checkpoint records
``col_feature_group=False`` in its ``config`` so ``TabICLClassifier(model_path=...)``
rebuilds the matching architecture (see ``serve/tabicl_predict.py``).

Checkpoints are written as ``step-<N>.ckpt`` (dict with keys
``config``/``state_dict``/``optimizer_state``/``scheduler_state``/``curr_step``).

Usage
-----
    python tabicl_train/train_small.py            # bounded small run (CPU prior)
    python tabicl_train/train_small.py --smoke     # ~50-step pipeline smoke test
    python tabicl_train/train_small.py --prior_device cuda   # generate prior on GPU
    python tabicl_train/train_small.py --max_steps 8000      # override any trainer flag
    python tabicl_train/train_small.py --dry_run             # print resolved config, exit

Any flag this runner does not recognise is forwarded to the trainer's arg parser
and overrides the baked-in default of the same name. See
``python -m tabicl.train --help`` for the full list.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.multiprocessing import set_start_method

from tabicl._model.tabicl import TabICL
from tabicl.train._run import Trainer
from tabicl.train._train_config import build_parser

HERE = Path(__file__).resolve().parent  # .../tabicl_train
sys.path.insert(0, str(HERE.parent))    # repo root, so `import mlops` works
from mlops.tracking import track_run, RunHandle  # noqa: E402  (after sys.path tweak)

# ---------------------------------------------------------------------------
# Verified small config (~2.57M params, 256-d row embedding).
# Source: experts/tabicl/entries/embeddings-and-small-training--2026-06-22.md
# Forwarded to the trainer's arg parser; explicit CLI flags override these.
# ---------------------------------------------------------------------------
SMALL_CONFIG: dict[str, str] = {
    # precision / device
    "--device": "cuda",
    "--dtype": "float16",
    "--amp": "True",
    # column embedder
    "--embed_dim": "64",
    "--col_num_blocks": "2",
    "--col_nhead": "4",
    "--col_num_inds": "64",
    # row interactor (row emb dim = embed_dim * row_num_cls = 64*4 = 256)
    "--row_num_blocks": "2",
    "--row_nhead": "4",
    "--row_num_cls": "4",
    "--row_rope_base": "100000",
    # ICL predictor
    "--icl_num_blocks": "4",
    "--icl_nhead": "4",
    "--ff_factor": "2",
    "--norm_first": "True",
    # synthetic prior (v1 mix_scm; on-the-fly)
    "--prior_type": "mix_scm",
    "--prior_device": "cpu",
    "--min_features": "2",
    "--max_features": "50",
    "--max_classes": "10",
    "--max_seq_len": "1024",
    "--min_train_size": "0.1",
    "--max_train_size": "0.9",
    "--batch_size_per_gp": "4",
    # batch / accumulation (keep VRAM modest; another sprint may share the GPU)
    # bs=32 measured ~1.2-2.1 s/step on the 4090 Laptop; bs=64 was ~5 s/step.
    "--batch_size": "32",
    "--micro_batch_size": "2",
    # optimisation
    "--lr": "1e-4",
    "--scheduler": "cosine_warmup",
    "--warmup_proportion": "0.1",
    "--gradient_clipping": "1.0",
    # bounded run (~1.5-2 h on the 4090 Laptop; override with --max_steps)
    "--max_steps": "3000",
    # logging off
    "--wandb_log": "False",
    # checkpointing
    "--save_temp_every": "200",
    "--save_perm_every": "1000",
    "--max_checkpoints": "5",
    # reproducibility
    "--np_seed": "42",
    "--torch_seed": "42",
}

# Smoke-mode overrides: short run, frequent saves.
SMOKE_OVERRIDES: dict[str, str] = {
    "--max_steps": "50",
    "--save_temp_every": "25",
    "--save_perm_every": "50",
}

# The one model-config key the v1 trainer can't set but that we must override.
COL_FEATURE_GROUP = False


class SmallTrainer(Trainer):
    """Trainer that disables column feature grouping so the v1 loop's ``d``
    argument is accepted by the v2 TabICL architecture.

    This mirrors ``tabicl.train._run.Trainer.build_model`` exactly, adding only
    ``col_feature_group=COL_FEATURE_GROUP`` to ``model_config``.

    MLflow wiring (Sprint 7): set ``trainer.mlflow_run`` to a
    :class:`mlops.tracking.RunHandle` before calling ``train()`` to stream
    per-step metrics and log each checkpoint as an artifact. Defaults to a no-op
    handle, so behaviour is unchanged when MLflow is not configured.
    """

    # Defaults; main() overrides mlflow_run with a live handle inside track_run().
    mlflow_run: RunHandle = RunHandle(active=False)
    _mlflow_step: int | None = None
    _mlflow_log_every: int = int(os.environ.get("MLFLOW_LOG_EVERY", "10"))

    def run_batch(self, batch):  # noqa: D401 - adds MLflow logging
        results = super().run_batch(batch)
        run = getattr(self, "mlflow_run", None)
        if run is not None and getattr(run, "active", False) and self.master_process:
            try:
                if self._mlflow_step is None:
                    self._mlflow_step = self.curr_step
                step = self._mlflow_step
                if step % max(1, self._mlflow_log_every) == 0:
                    metrics = {k: v for k, v in results.items() if isinstance(v, (int, float))}
                    try:
                        metrics["lr"] = self.scheduler.get_last_lr()[0]
                    except Exception:
                        pass
                    run.log_metrics(metrics, step=step)
                self._mlflow_step = step + 1
            except Exception:
                pass  # logging must never break training
        return results

    def save_checkpoint(self, name: str):  # noqa: D401 - adds MLflow artifact log
        super().save_checkpoint(name)
        run = getattr(self, "mlflow_run", None)
        if run is not None and getattr(run, "active", False) and self.master_process:
            ckpt_path = os.path.join(self.config.checkpoint_dir, name)
            run.log_artifact(ckpt_path, artifact_path="checkpoints")

    def build_model(self):  # noqa: D401 - mirrors parent
        self.model_config = {
            "max_classes": self.config.max_classes,
            "embed_dim": self.config.embed_dim,
            "col_num_blocks": self.config.col_num_blocks,
            "col_nhead": self.config.col_nhead,
            "col_num_inds": self.config.col_num_inds,
            "col_feature_group": COL_FEATURE_GROUP,  # <-- the fix
            "row_num_blocks": self.config.row_num_blocks,
            "row_nhead": self.config.row_nhead,
            "row_num_cls": self.config.row_num_cls,
            "row_rope_base": self.config.row_rope_base,
            "icl_num_blocks": self.config.icl_num_blocks,
            "icl_nhead": self.config.icl_nhead,
            "ff_factor": self.config.ff_factor,
            "dropout": self.config.dropout,
            "activation": self.config.activation,
            "norm_first": self.config.norm_first,
        }

        model = TabICL(**self.model_config)
        model.to(device=self.config.device)

        if self.master_process:
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Model has {num_params} parameters (col_feature_group={COL_FEATURE_GROUP}).")

        if self.config.freeze_col:
            model.col_embedder.eval()
            for param in model.col_embedder.parameters():
                param.requires_grad = False
        if self.config.freeze_row:
            model.row_interactor.eval()
            for param in model.row_interactor.parameters():
                param.requires_grad = False
        if self.config.freeze_icl:
            model.icl_predictor.eval()
            for param in model.icl_predictor.parameters():
                param.requires_grad = False

        if self.config.model_compile:
            model = torch.compile(model, dynamic=True)
            if self.master_process:
                print("Model compiled successfully.")

        # Single-GPU only here (no DDP); keep parity with parent attributes.
        self.model = model
        self.raw_model = model


def _resolve_trainer_argv(argv: list[str]) -> tuple[list[str], bool]:
    """Parse runner-level flags, return (trainer_argv, dry_run)."""
    runner = argparse.ArgumentParser(
        add_help=True,
        description="Train a small TabICLv2-architecture demo model.",
        epilog="Unknown flags are forwarded to the trainer and override baked-in defaults.",
    )
    runner.add_argument("--smoke", action="store_true",
                        help="Short pipeline smoke test (~50 steps) into checkpoints_smoke/.")
    runner.add_argument("--checkpoint_dir", default=None,
                        help="Checkpoint dir (default: tabicl_train/checkpoints, or checkpoints_smoke with --smoke).")
    runner.add_argument("--dry_run", action="store_true",
                        help="Print the resolved trainer args and exit.")
    args, passthrough = runner.parse_known_args(argv)

    config = dict(SMALL_CONFIG)
    if args.smoke:
        config.update(SMOKE_OVERRIDES)

    if args.checkpoint_dir is not None:
        config["--checkpoint_dir"] = args.checkpoint_dir
    else:
        config["--checkpoint_dir"] = str(HERE / ("checkpoints_smoke" if args.smoke else "checkpoints"))

    trainer_argv: list[str] = []
    for k, v in config.items():
        trainer_argv += [k, v]
    # passthrough comes last so the trainer's argparse keeps the override value
    trainer_argv += passthrough
    return trainer_argv, args.dry_run


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    trainer_argv, dry_run = _resolve_trainer_argv(argv)

    config = build_parser().parse_args(trainer_argv)
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    print("Resolved trainer args:\n  " + " ".join(trainer_argv), flush=True)
    if dry_run:
        return 0

    try:
        set_start_method("spawn")
    except RuntimeError:
        pass

    trainer = SmallTrainer(config)

    # --- MLflow tracking (no-op unless MLFLOW_TRACKING_URI is set) ----------- #
    # Params = the full resolved trainer config + the injected col_feature_group.
    params = {k: v for k, v in vars(config).items()}
    params["col_feature_group"] = COL_FEATURE_GROUP
    params["arch"] = "TabICLv2 small (~2.57M); v1 loop + mix_scm prior"
    run_name = os.environ.get("MLFLOW_RUN_NAME", f"train-step{config.max_steps}")
    experiment = os.environ.get("MLFLOW_EXPERIMENT", "tabcl-train")
    tags = {"compute_host": os.environ.get("HOSTNAME", "unknown"), "smoke": str("--smoke" in argv)}

    with track_run(run_name, params=params, experiment=experiment, tags=tags) as run:
        trainer.mlflow_run = run
        trainer.train()
        # Final artifacts: the last checkpoint + the recipe doc (if present).
        final_ckpt = os.path.join(config.checkpoint_dir, f"step-{config.max_steps}.ckpt")
        run.log_artifact(final_ckpt, artifact_path="checkpoints")
        run.log_artifact(str(HERE / "config.md"), artifact_path="config")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
