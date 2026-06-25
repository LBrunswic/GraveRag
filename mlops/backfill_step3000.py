#!/usr/bin/env python
"""Back-fill the completed `step-3000` TabICL training run into MLflow.

Zero-compute validation of the tracking stack: it reconstructs the finished run
from on-disk artefacts (no GPU, no training) so the existing model lands in the
MLflow registry/UI.

Sources (all already on disk):
  - metric curve + resolved hyperparams : tabicl_train/train.log  (tqdm postfix)
  - human-readable recipe               : tabicl_train/config.md
  - model artifact                      : tabicl_train/checkpoints/step-3000.ckpt

Run it with MLFLOW_TRACKING_URI pointing at the (tunnelled) server, e.g.:

    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
      python mlops/backfill_step3000.py

The metric curve is replayed with MlflowClient.log_batch (fast over the tunnel);
run lifecycle / params / artifact go through the shared mlops.tracking helper.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from mlops.tracking import track_run  # noqa: E402

TRAIN_DIR = REPO / "tabicl_train"
TRAIN_LOG = TRAIN_DIR / "train.log"
CONFIG_MD = TRAIN_DIR / "config.md"
CKPT = TRAIN_DIR / "checkpoints" / "step-3000.ckpt"

EXPERIMENT = "tabcl-train"
RUN_NAME = "step-3000"

# tqdm postfix line:  "...| 2999/3000 [...] accuracy=0.688, ce=0.742, prior_time=0.44, train_time=0.297"
_STEP_RE = re.compile(
    r"\|\s*(\d+)/3000\b.*?accuracy=([0-9.]+),\s*ce=([0-9.]+)"
    r"(?:,\s*prior_time=([0-9.]+))?(?:,\s*train_time=([0-9.]+))?"
)
_PARAM_RE = re.compile(r"--([A-Za-z_]+)\s+(\S+)")
_NPARAM_RE = re.compile(r"Model has (\d+) parameters")


def parse_train_log(path: Path):
    """Return (params: dict, num_params: int|None, curve: dict[step]->(acc,ce,pt,tt))."""
    text = path.read_text(errors="replace").replace("\r", "\n")
    params: dict[str, str] = {}
    num_params = None
    curve: dict[int, tuple] = {}
    for line in text.split("\n"):
        if "Resolved trainer args:" in line or line.strip().startswith("--"):
            for k, v in _PARAM_RE.findall(line):
                params.setdefault(k, v)
        m = _NPARAM_RE.search(line)
        if m:
            num_params = int(m.group(1))
        sm = _STEP_RE.search(line)
        if sm:
            step = int(sm.group(1))
            acc = float(sm.group(2))
            ce = float(sm.group(3))
            pt = float(sm.group(4)) if sm.group(4) else None
            tt = float(sm.group(5)) if sm.group(5) else None
            curve[step] = (acc, ce, pt, tt)  # last write per step wins
    return params, num_params, curve


def main() -> int:
    for p in (TRAIN_LOG, CONFIG_MD, CKPT):
        if not p.exists():
            print(f"[backfill] missing required input: {p}", file=sys.stderr)
            return 1

    params, num_params, curve = parse_train_log(TRAIN_LOG)
    if not curve:
        print("[backfill] could not parse any metric points from train.log", file=sys.stderr)
        return 1

    steps = sorted(curve)
    final_step = steps[-1]
    final_acc, final_ce, _, _ = curve[final_step]
    print(f"[backfill] parsed {len(curve)} metric points "
          f"(steps {steps[0]}..{final_step}); final accuracy={final_acc}, ce={final_ce}")

    log_params = dict(params)
    if num_params is not None:
        log_params["num_params"] = num_params
    log_params["col_feature_group"] = "False"  # injected by SmallTrainer, not a CLI flag
    log_params["arch"] = "TabICLv2 (small ~2.57M); v1 loop + mix_scm prior"
    log_params["compute_host"] = "node1 (RTX 4090 24GB)"
    log_params["source"] = "back-filled from train.log/config.md"

    tags = {
        "backfilled": "true",
        "checkpoint": CKPT.name,
        "ckpt_bytes": str(CKPT.stat().st_size),
        "final_step": str(final_step),
        "config_md": "tabicl_train/config.md",
    }

    with track_run(RUN_NAME, params=log_params, experiment=EXPERIMENT, tags=tags) as run:
        if not run.active:
            print("[backfill] MLflow not configured (no-op). Set MLFLOW_TRACKING_URI and retry.",
                  file=sys.stderr)
            return 1

        # Replay the curve in batches (fast over the tunnel) via the low-level client.
        from mlflow.entities import Metric
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        base_ts = int(time.time() * 1000)
        metrics: list[Metric] = []
        for step in steps:
            acc, ce, pt, tt = curve[step]
            ts = base_ts + step  # monotonic; UI x-axis uses `step`
            metrics.append(Metric("accuracy", acc, ts, step))
            metrics.append(Metric("ce", ce, ts, step))
            if pt is not None:
                metrics.append(Metric("prior_time", pt, ts, step))
            if tt is not None:
                metrics.append(Metric("train_time", tt, ts, step))

        CHUNK = 900  # MLflow log_batch caps at 1000 metrics/call
        for i in range(0, len(metrics), CHUNK):
            client.log_batch(run.run_id, metrics=metrics[i:i + CHUNK])
        print(f"[backfill] logged {len(metrics)} metric values across {len(steps)} steps")

        # Final summary metrics (single point each, easy to read in the UI table).
        run.log_metric("final_accuracy", final_acc, step=final_step)
        run.log_metric("final_ce", final_ce, step=final_step)

        # The model + the human-readable recipe as artifacts.
        run.log_artifact(str(CKPT), artifact_path="checkpoints")
        run.log_artifact(str(CONFIG_MD), artifact_path="config")
        print(f"[backfill] logged artifact {CKPT.name} "
              f"({CKPT.stat().st_size/1e6:.1f} MB) + config.md ; run_id={run.run_id}")

    print("[backfill] done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
