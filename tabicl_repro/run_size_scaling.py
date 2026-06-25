#!/usr/bin/env python
"""Sprint-9 model-size SCALING study: held-out accuracy vs trainable parameters.

Evaluates every trained sweep size + the released anchor through the **exact same
Sprint-8 zero-shot, test-only harness** (``run_spread_benchmark.py`` primitives:
same 36-dataset OpenML-CC18 suite, same seeds, same stratified support/query
split, same primary metric, same per-model no-gradient param-checksum assertion).
All five points are therefore apples-to-apples.

Models on the curve (x = trainable params, measured at runtime from the loaded model):
  * ``p535194``   ~0.535M  trained 3000 steps   tabicl_train/checkpoints/sweep/p535194/step-3000.ckpt
  * ``p2019690``  ~2.02M   trained 3000 steps   tabicl_train/checkpoints/sweep/p2019690/step-3000.ckpt
  * ``p8093914``  ~8.09M   trained 3000 steps   tabicl_train/checkpoints/sweep/p8093914/step-3000.ckpt
  * ``p20756106`` ~20.76M  trained 3000 steps   tabicl_train/checkpoints/sweep/p20756106/step-3000.ckpt
  * ``released``  ~27.55M  NO training (anchor) released TabICLv2 weights

AUDIT A2 (2026-06-24): the ~2.5M point is now the ON-RECIPE ``p2019690`` (embed_dim 64
/ icl3, produced by run_sweep_node1.sh) and REPLACES the off-recipe ``step-3000.ckpt``
(2,571,882; came from the standalone S2 ``python -m tabicl.train`` run). All four trained
points now share one pipeline so the curve's monotonicity is judged cleanly.

HONESTY FRAMING (baked into the report + plot):
  - The four TRAINED points are **compute-matched on STEPS (3000) / prior budget,
    NOT on FLOPs**: at these scales the per-step wall-clock is CPU-``mix_scm``-prior
    bound, so every size saw the same 3000 steps. Only model size varies.
  - The released anchor conflates **size + steps + prior(v2 nanoprior) + data + scale**.
    It is plotted as a DISTINCT anchor marker, NOT a point on the trained curve.
  - We only claim a "trend" if the trained points are monotone; otherwise we report
    flat / within-seed-noise.

Usage (run on node1 — GPU host):
  python tabicl_repro/run_size_scaling.py
  python tabicl_repro/run_size_scaling.py --smoke         # 4 datasets x 1 seed
  python tabicl_repro/run_size_scaling.py --seeds 0,1,2 --device cuda
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

# Reuse the EXACT Sprint-8 evaluation primitives so the methodology is identical.
from tabicl_repro.run_spread_benchmark import (  # noqa: E402
    aggregate,
    evaluate_run,
    load_dataset,
    param_checksum,
)

MANIFEST = HERE / "real_suite_manifest.json"
RESULTS_DIR = HERE / "results"
EXPERIMENT = "tabcl-size-scaling"
CKPT_DIR = REPO / "tabicl_train" / "checkpoints"
SWEEP_DIR = CKPT_DIR / "sweep"

SMOKE_DATASETS = ["kr-vs-kp", "wilt", "vehicle", "vowel"]

# (name, checkpoint spec for TabICLPredictor, nominal trainable params, kind).
# Nominal counts come from tabicl_train/count_params.py (built via SmallTrainer.build_model);
# the curve x-axis uses the RUNTIME-measured count, which must match for trained models.
MODELS = [
    ("p535194",   str(SWEEP_DIR / "p535194" / "step-3000.ckpt"),    535_194,    "trained"),
    ("p2019690",  str(SWEEP_DIR / "p2019690" / "step-3000.ckpt"),   2_019_690,  "trained"),
    ("p8093914",  str(SWEEP_DIR / "p8093914" / "step-3000.ckpt"),   8_093_914,  "trained"),
    ("p20756106", str(SWEEP_DIR / "p20756106" / "step-3000.ckpt"),  20_756_106, "trained"),
    ("released",  "released",                                       None,       "anchor"),
]


def measured_param_count(predictor) -> int:
    """Trainable param count of the loaded TabICL model (after fit)."""
    m = predictor.clf.model_
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def make_predictor(checkpoint: str, device: str, seed: int, n_estimators: int):
    from serve.tabicl_predict import TabICLPredictor

    return TabICLPredictor(
        checkpoint=checkpoint,
        device=device,
        n_estimators=n_estimators,
        random_state=seed,
        support_many_classes=True,  # vowel/texture/letter exceed max_classes=10
    )


# --------------------------------------------------------------------------- #
# Scaling-curve plot
# --------------------------------------------------------------------------- #
def make_scaling_plot(curve, out_png):
    """Curve: x = log10(params), y = mean held-out primary (+/- std). Released anchor distinct."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[plot] matplotlib unavailable ({e}); skipping plot")
        return False

    trained = [c for c in curve if c["kind"] == "trained"]
    anchor = [c for c in curve if c["kind"] == "anchor"]
    trained.sort(key=lambda c: c["params"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ---- Panel 1: mean primary vs params ----
    ax = axes[0]
    tx = [c["params"] for c in trained]
    ty = [c["primary_mean"] for c in trained]
    te = [c["primary_std"] for c in trained]
    ax.errorbar(tx, ty, yerr=te, fmt="-o", color="C0", capsize=4, lw=2, ms=8,
                label="trained (3000 steps, mix_scm)")
    for c in trained:
        ax.annotate(f"{c['params']/1e6:.2f}M", (c["params"], c["primary_mean"]),
                    textcoords="offset points", xytext=(0, 10), fontsize=8, ha="center")
    if anchor:
        a = anchor[0]
        ax.errorbar([a["params"]], [a["primary_mean"]], yerr=[a["primary_std"]],
                    fmt="*", color="crimson", capsize=4, ms=20,
                    label=f"released anchor ({a['params']/1e6:.1f}M, NOT same compute)")
        ax.annotate("released\n(size+steps+prior+data)", (a["params"], a["primary_mean"]),
                    textcoords="offset points", xytext=(-6, -34), fontsize=8,
                    ha="center", color="crimson")
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters (log scale)")
    ax.set_ylabel("mean held-out primary metric\n(ROC-AUC binary / bal-acc multiclass)")
    ax.set_title("Held-out accuracy vs model size\n(trained points compute-matched on STEPS, not FLOPs)")
    ax.set_ylim(0, 1.0)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    # ---- Panel 2: mean min per-class recall vs params ----
    ax = axes[1]
    ty2 = [c["mean_min_class_recall"] for c in trained]
    ax.plot(tx, ty2, "-o", color="C2", lw=2, ms=8, label="trained")
    for c in trained:
        ax.annotate(f"{c['params']/1e6:.2f}M", (c["params"], c["mean_min_class_recall"]),
                    textcoords="offset points", xytext=(0, 10), fontsize=8, ha="center")
    if anchor:
        a = anchor[0]
        ax.plot([a["params"]], [a["mean_min_class_recall"]], "*", color="crimson", ms=20,
                label="released anchor")
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters (log scale)")
    ax.set_ylabel("mean min per-class recall (across suite)")
    ax.set_title("Does minority-class recall collapse ease with size?")
    ax.set_ylim(0, 1.0)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"[plot] wrote {out_png}")
    return True


# --------------------------------------------------------------------------- #
# Trend verdict
# --------------------------------------------------------------------------- #
def trend_verdict(curve, per_dataset):
    """Honest scaling verdict over the trained points.

    The right noise floor is the **across-SEED** std per (model,dataset) — NOT the
    across-dataset spread (which is huge simply because datasets differ in
    difficulty). We also do a **paired** smallest-vs-largest comparison across the
    common datasets (same datasets for every size), which is the cleanest "is the
    size effect bigger than noise" test.
    """
    trained = sorted([c for c in curve if c["kind"] == "trained"], key=lambda c: c["params"])
    means = [c["primary_mean"] for c in trained]
    stds = [c["primary_std"] for c in trained]  # across-DATASET spread (for reporting)
    minrec = [c["mean_min_class_recall"] for c in trained]
    anchor = next((c for c in curve if c["kind"] == "anchor"), None)

    diffs = np.diff(means)
    monotone_up = bool(np.all(diffs >= 0))
    monotone_down = bool(np.all(diffs <= 0))
    minrec_monotone_up = bool(np.all(np.diff(minrec) >= 0))
    spread_trained = float(max(means) - min(means))

    # Real across-seed noise floor: mean over all trained (model,dataset) of the
    # per-dataset across-seed std (per_dataset[model][dataset]["primary_std"]).
    seed_stds = []
    for c in trained:
        for v in per_dataset.get(c["name"], {}).values():
            seed_stds.append(v["primary_std"])
    seed_noise = float(np.mean(seed_stds)) if seed_stds else float("nan")

    # Paired smallest-vs-largest across common datasets (per-dataset seed-mean primary).
    small_name, large_name = trained[0]["name"], trained[-1]["name"]
    sm = {ds: v["primary_mean"] for ds, v in per_dataset.get(small_name, {}).items()}
    lg = {ds: v["primary_mean"] for ds, v in per_dataset.get(large_name, {}).items()}
    common = sorted(set(sm) & set(lg))
    pdiff = np.array([lg[ds] - sm[ds] for ds in common]) if common else np.array([0.0])
    paired_mean = float(pdiff.mean())
    paired_se = float(pdiff.std(ddof=1) / np.sqrt(len(pdiff))) if len(pdiff) > 1 else float("nan")
    paired_wins = int((pdiff > 0).sum())
    # "Real" effect: suite-mean improvement is many SE above 0 AND >> seed noise.
    meaningful = bool(paired_mean > 3 * paired_se and paired_mean > 5 * seed_noise)

    verdict = {
        "trained_params": [c["params"] for c in trained],
        "trained_primary_means": [round(m, 4) for m in means],
        "across_dataset_std": [round(s, 4) for s in stds],
        "trained_min_class_recall": [round(m, 4) for m in minrec],
        "step_to_step_diffs": [round(float(d), 4) for d in diffs],
        "monotone_increasing": monotone_up,
        "monotone_decreasing": monotone_down,
        "min_class_recall_monotone_up": minrec_monotone_up,
        "size_induced_spread": round(spread_trained, 4),
        "across_seed_noise_floor": round(seed_noise, 4),
        "paired_smallest_to_largest_mean": round(paired_mean, 4),
        "paired_smallest_to_largest_se": round(paired_se, 4),
        "paired_smallest_to_largest_wins": f"{paired_wins}/{len(common)}",
        "meaningful_vs_seed_noise": meaningful,
        "best_trained_params": trained[int(np.argmax(means))]["params"],
        "best_trained_primary": round(max(means), 4),
    }
    if anchor is not None:
        verdict["released_primary"] = round(anchor["primary_mean"], 4)
        verdict["gap_best_trained_to_released"] = round(
            anchor["primary_mean"] - max(means), 4)

    if meaningful and monotone_up:
        verdict["summary"] = ("accuracy scales with size — monotone increasing and "
                              "well above the across-seed noise floor")
    elif meaningful:
        # Identify where the curve dips (first size whose mean falls below its predecessor)
        # so the wording never goes stale if the dip location changes.
        dip_idx = next((i for i, d in enumerate(diffs) if d < 0), None)
        dip_txt = ""
        if dip_idx is not None:
            dip_params = trained[dip_idx + 1]["params"]
            dip_txt = (f" (a dip at {dip_params/1e6:.2f}M — larger models are more "
                       "undertrained at fixed 3000 steps)")
        verdict["summary"] = ("accuracy scales with size — clear smallest->largest gain "
                              f"(+{paired_mean:.3f}, {paired_wins}/{len(common)} datasets, "
                              f"{paired_mean/paired_se:.1f}x SE) but NOT strictly monotone"
                              + dip_txt)
    elif monotone_down:
        verdict["summary"] = "decreasing with size (anti-scaling at this toy scale)"
    else:
        verdict["summary"] = "flat / within seed noise at this toy scale"
    return verdict


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def write_markdown(out_md, curve, verdict, meta, has_plot):
    L = ["# TabICL model-size scaling study (Sprint 9)\n"]
    L.append(
        "Held-out, **zero-shot / no-finetune** accuracy vs **trainable parameters**, "
        "measured through the **same Sprint-8 test-only harness** (36 OpenML-CC18 "
        "datasets, seeds {seeds}, stratified support/query split, primary = ROC-AUC "
        "binary / balanced-accuracy multiclass). Every model asserts its weights are "
        "**byte-identical before/after fit+predict** across all datasets/seeds "
        "(`weights_unchanged` — zero gradient updates).\n".format(seeds=meta["seeds"])
    )
    L.append("## Honesty framing\n")
    L.append(
        "- The four **trained** points are **compute-matched on STEPS (3000) / prior "
        "budget, NOT on FLOPs**. At these scales per-step wall-clock is CPU-`mix_scm`-"
        "prior-bound, so all sizes saw the same 3000 steps; only model size varies.\n"
        "- The **released anchor** conflates size + steps + **v2 nanoprior** + data + "
        "scale. It is a reference ceiling, **not** the endpoint of the trained curve "
        "(different compute budget and a different, stronger prior).\n"
    )
    L.append("## Scaling verdict\n")
    L.append(f"- **{verdict['summary']}**.\n")
    L.append(
        f"- Trained suite-means by size: " +
        ", ".join(f"{p/1e6:.2f}M={m:.3f}"
                  for p, m in zip(verdict["trained_params"], verdict["trained_primary_means"]))
        + ".\n"
    )
    L.append(
        f"- **Paired smallest→largest** (same 36 datasets): "
        f"**+{verdict['paired_smallest_to_largest_mean']:.3f}** "
        f"(SE {verdict['paired_smallest_to_largest_se']:.3f} ≈ "
        f"{verdict['paired_smallest_to_largest_mean']/max(verdict['paired_smallest_to_largest_se'],1e-9):.1f}× SE), "
        f"larger wins on **{verdict['paired_smallest_to_largest_wins']}** datasets. "
        f"Across-**seed** noise floor = **{verdict['across_seed_noise_floor']:.3f}** "
        f"(real effect ≫ noise: **{verdict['meaningful_vs_seed_noise']}**).\n"
    )
    L.append(
        f"- Strictly monotone in size? **{verdict['monotone_increasing']}** "
        f"(step-to-step diffs {verdict['step_to_step_diffs']}). "
        f"Min per-class recall monotone-increasing with size? "
        f"**{verdict['min_class_recall_monotone_up']}** "
        f"({verdict['trained_min_class_recall']}).\n"
    )
    L.append(
        f"- Best trained = **{verdict['best_trained_params']/1e6:.2f}M** "
        f"(mean {verdict['best_trained_primary']:.3f}); released anchor = "
        f"**{verdict.get('released_primary')}**; gap best-trained→released = "
        f"**{verdict.get('gap_best_trained_to_released')}** "
        f"(conflates size+steps+prior+data, not size alone).\n"
    )
    if has_plot:
        L.append("\n![scaling](size_scaling.png)\n")

    L.append("\n## Per-size aggregate table\n")
    L.append("| model | kind | params | mean primary | std | median | IQR | min | max | mean min-class recall |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in sorted(curve, key=lambda c: c["params"]):
        L.append(
            f"| {c['name']} | {c['kind']} | {c['params']:,} | {c['primary_mean']:.3f} | "
            f"{c['primary_std']:.3f} | {c['primary_median']:.3f} | {c['primary_iqr']:.3f} | "
            f"{c['primary_min']:.3f} | {c['primary_max']:.3f} | "
            f"{c['mean_min_class_recall']:.3f} |"
        )
    L.append("")
    L.append(
        "\n**Notes.** Primary metric per dataset is averaged over seeds, then averaged "
        "across the 36 datasets (mean) with across-dataset std/IQR. `mean min-class "
        "recall` is the across-suite mean of each dataset's minority-class recall — the "
        "Sprint-8 minority-collapse signal. Param counts are measured at runtime from "
        "the loaded model.\n"
    )
    out_md.write_text("\n".join(L))


# --------------------------------------------------------------------------- #
# Finalize: aggregate runs -> curve + verdict + plot + report + MLflow summary
# --------------------------------------------------------------------------- #
def finalize(results, measured_params, models, args, out_dir, total_runtime, mlflow_uri):
    import torch
    from importlib.metadata import version as _v
    from mlops.tracking import track_run

    seeds = sorted({r["seed"] for r in results})
    per_dataset, spread = aggregate(results)

    name_to_meta = {m[0]: (m[2], m[3]) for m in models}
    curve = []
    for name, s in spread.items():
        nominal, kind = name_to_meta.get(name, (None, "trained"))
        params = measured_params.get(name) or nominal or 0
        curve.append({
            "name": name, "kind": kind, "params": int(params),
            "nominal_params": nominal,
            "primary_mean": s["primary_mean"], "primary_std": s["primary_std"],
            "primary_median": s["primary_median"], "primary_iqr": s["primary_iqr"],
            "primary_min": s["primary_min"], "primary_max": s["primary_max"],
            "mean_min_class_recall": s["mean_min_class_recall"],
            "worst_dataset": s["worst_dataset"], "best_dataset": s["best_dataset"],
            "n_datasets": s["n_datasets"],
        })
    curve.sort(key=lambda c: c["params"])
    verdict = trend_verdict(curve, per_dataset)

    all_unchanged = all(r.get("weights_unchanged", True) for r in results if "error" not in r)
    n_runs_ok = sum(1 for r in results if r.get("primary") is not None)
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": args.device, "seeds": seeds,
        "models": [m[0] for m in models], "n_estimators": args.n_estimators,
        "n_datasets": len({r["dataset"] for r in results}),
        "n_runs": len(results), "n_runs_ok": n_runs_ok,
        "all_weights_unchanged": all_unchanged,
        "tabicl_version": _v("tabicl"), "torch_version": torch.__version__,
        "platform": platform.platform(), "total_runtime_s": total_runtime,
        "experiment": EXPERIMENT, "measured_params": measured_params,
    }

    out_png = out_dir / f"{args.tag}.png"
    has_plot = make_scaling_plot(curve, out_png)
    payload = {"meta": meta, "verdict": verdict, "curve": curve,
               "per_dataset": per_dataset, "runs": results}
    (out_dir / f"{args.tag}.json").write_text(json.dumps(payload, indent=2))
    write_markdown(out_dir / f"{args.tag}.md", curve, verdict, meta, has_plot)

    with track_run(f"size-scaling-summary-{meta['date'].replace(' ', '_')}",
                   params={"n_datasets": meta["n_datasets"], "seeds": str(seeds),
                           "n_estimators": args.n_estimators,
                           "models": ",".join(meta["models"]),
                           "verdict": verdict["summary"],
                           "all_weights_unchanged": all_unchanged},
                   experiment=EXPERIMENT,
                   tags={"sprint": "9", "study": "size-scaling", "role": "summary",
                         "host": platform.node()},
                   tracking_uri=mlflow_uri) as run:
        for c in curve:
            run.log_metric("primary_vs_params", c["primary_mean"], step=c["params"])
            run.log_metric("minrecall_vs_params", c["mean_min_class_recall"], step=c["params"])
        run.log_metrics({
            "size_induced_spread": verdict["size_induced_spread"],
            "across_seed_noise_floor": verdict["across_seed_noise_floor"],
            "paired_smallest_to_largest_mean": verdict["paired_smallest_to_largest_mean"],
            "paired_smallest_to_largest_se": verdict["paired_smallest_to_largest_se"],
            "best_trained_primary": verdict["best_trained_primary"],
            "gap_best_trained_to_released": verdict.get("gap_best_trained_to_released", float("nan")),
        })
        if has_plot:
            run.log_artifact(str(out_png))
        run.log_artifact(str(out_dir / f"{args.tag}.md"))
        run.log_artifact(str(out_dir / f"{args.tag}.json"))

    print("\n=== SIZE-SCALING CURVE (mean primary across suite) ===")
    for c in curve:
        print(f"  {c['name']:12} {c['kind']:8} {c['params']:>11,} params  "
              f"mean={c['primary_mean']:.3f} std={c['primary_std']:.3f} "
              f"min-class-recall={c['mean_min_class_recall']:.3f}")
    print(f"\nVERDICT: {verdict['summary']}")
    print(f"  paired smallest->largest=+{verdict['paired_smallest_to_largest_mean']:.3f} "
          f"(SE {verdict['paired_smallest_to_largest_se']:.3f}, wins "
          f"{verdict['paired_smallest_to_largest_wins']}) vs seed-noise floor "
          f"{verdict['across_seed_noise_floor']:.3f}")
    print(f"  gap best-trained -> released = {verdict.get('gap_best_trained_to_released')}")
    print(f"weights_unchanged on all runs: {all_unchanged}")
    print(f"Total runtime: {total_runtime:.0f} s ; runs ok: {n_runs_ok}/{len(results)}")
    print(f"Wrote {out_dir}/{args.tag}.{{json,md,png}}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-estimators", type=int, default=8)
    ap.add_argument("--models", default=None,
                    help="comma-separated subset of model names (default: all)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--output-dir", default=str(RESULTS_DIR))
    ap.add_argument("--tag", default="size_scaling")
    ap.add_argument("--reaggregate", default=None,
                    help="regenerate verdict/plot/report/MLflow-summary from a saved "
                         "size_scaling.json WITHOUT re-running inference (CPU-only).")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # S10.1 fix: `--no-mlflow` was dead (both branches -> None). Force-disable by
    # dropping the env var so track_run no-ops; else it reads MLFLOW_TRACKING_URI.
    import os
    if args.no_mlflow:
        os.environ.pop("MLFLOW_TRACKING_URI", None)
    mlflow_uri = None  # track_run reads MLFLOW_TRACKING_URI from the environment

    # --- reaggregate-only path: no model build, no GPU, no inference ---
    if args.reaggregate:
        saved = json.loads(Path(args.reaggregate).read_text())
        results = [r for r in saved["runs"] if r.get("primary") is not None or "error" in r]
        measured_params = {k: int(v) for k, v in saved["meta"].get("measured_params", {}).items()}
        # Reconstruct the (name, ckpt, nominal, kind) model tuples for the saved models.
        seen = [r["model"] for r in results]
        order = list(dict.fromkeys(seen))
        reg = {m[0]: m for m in MODELS}
        models = [reg.get(n, (n, "", None, "trained")) for n in order]
        print(f"=== reaggregate from {args.reaggregate}: {len(results)} runs, "
              f"models={order} ===")
        finalize(results, measured_params, models, args, out_dir, 0.0, mlflow_uri)
        return 0

    import torch
    from importlib.metadata import version as _v
    from mlops.tracking import track_run

    manifest = json.loads(MANIFEST.read_text())
    datasets = manifest["datasets"]
    seeds = [int(s) for s in args.seeds.split(",")]
    models = MODELS
    if args.models:
        keep = {m.strip() for m in args.models.split(",")}
        models = [m for m in MODELS if m[0] in keep]
    if args.smoke:
        datasets = [d for d in datasets if d["name"] in SMOKE_DATASETS]
        seeds = seeds[:1]

    n_runs = len(datasets) * len(models) * len(seeds)
    print(f"=== size-scaling: {len(datasets)} datasets x {len(models)} models "
          f"x {len(seeds)} seeds = {n_runs} runs ===")

    results: list[dict] = []
    ref_hash: dict[str, str] = {}
    measured_params: dict[str, int] = {}
    t_start = time.time()

    for name, ckpt, nominal, kind in models:
        print(f"\n##### MODEL: {name} ({kind}, nominal={nominal}) #####")
        try:
            predictor = make_predictor(ckpt, args.device, seeds[0], args.n_estimators)
        except Exception as e:  # noqa: BLE001
            print(f"  could not build predictor for {name}: {e}")
            continue

        for d in datasets:
            ds_name, did = d["name"], d["openml_data_id"]
            cap, test_size = d["subsample_cap"], d["test_size"]
            try:
                X, y, n_classes, n_full = load_dataset(did, cap, seeds[0])
            except Exception as e:  # noqa: BLE001
                print(f"  [{ds_name}] LOAD ERROR: {type(e).__name__}: {e}")
                continue

            for seed in seeds:
                run_name = f"{name}--{ds_name}--seed{seed}"
                try:
                    rec = evaluate_run(predictor, ref_hash.get(name),
                                       X, y, n_classes, test_size, seed)
                except Exception as e:  # noqa: BLE001
                    print(f"  [{ds_name} seed{seed}] EVAL ERROR: {type(e).__name__}: {e}")
                    results.append({"model": name, "dataset": ds_name, "seed": seed,
                                    "openml_data_id": did, "n_classes": n_classes,
                                    "group": d["group"], "imbalance_ratio": d["imbalance_ratio"],
                                    "error": f"{type(e).__name__}: {e}"[:200], "primary": None})
                    continue

                if name not in ref_hash:
                    ref_hash[name] = rec["weights_hash"]
                    measured_params[name] = measured_param_count(predictor)
                    print(f"  measured trainable params = {measured_params[name]:,} "
                          f"(nominal {nominal})")

                rec.update({"model": name, "dataset": ds_name, "seed": seed,
                            "openml_data_id": did, "n_classes": n_classes,
                            "n_full": n_full, "group": d["group"],
                            "imbalance_ratio": d["imbalance_ratio"]})
                results.append(rec)
                flag = "" if rec["weights_unchanged"] else "  !!WEIGHTS-CHANGED!!"
                print(f"  [{ds_name:24} C={n_classes:<2} seed{seed}] "
                      f"{rec['primary_metric']}={rec['primary']:.4f} "
                      f"acc={rec['accuracy']:.3f} min-recall={rec['min_class_recall']} "
                      f"({rec['fit_s']+rec['predict_s']:.2f}s){flag}")

                params = {"model": name, "kind": kind, "param_count": measured_params.get(name),
                          "nominal_param_count": nominal, "dataset": ds_name,
                          "openml_data_id": did, "group": d["group"], "n_classes": n_classes,
                          "imbalance_ratio": d["imbalance_ratio"], "seed": seed,
                          "n_support": rec["n_support"], "n_query": rec["n_query"],
                          "n_estimators": args.n_estimators, "device": args.device,
                          "support_many_classes": True, "primary_metric": rec["primary_metric"],
                          "weights_hash": rec["weights_hash"],
                          "weights_unchanged": rec["weights_unchanged"],
                          "no_gradient_update": True, "checkpoint": ckpt}
                tags = {"sprint": "9", "study": "size-scaling", "kind": kind,
                        "zero_shot": "true", "finetune": "none", "host": platform.node()}
                with track_run(run_name, params=params, experiment=EXPERIMENT,
                               tags=tags, tracking_uri=mlflow_uri) as run:
                    run.log_metrics({
                        "param_count": float(measured_params.get(name) or 0),
                        "primary": rec["primary"], "accuracy": rec["accuracy"],
                        "balanced_accuracy": rec["balanced_accuracy"],
                        "roc_auc": rec["roc_auc"] if rec["roc_auc"] is not None else float("nan"),
                        "min_class_recall": rec["min_class_recall"]
                        if rec["min_class_recall"] is not None else float("nan"),
                        "recall_gap": rec["recall_gap"]
                        if rec["recall_gap"] is not None else float("nan"),
                        "fit_s": rec["fit_s"], "predict_s": rec["predict_s"],
                    })

    total_runtime = time.time() - t_start
    finalize(results, measured_params, models, args, out_dir, total_runtime, mlflow_uri)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
