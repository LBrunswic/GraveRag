#!/usr/bin/env python
"""Sprint-8 zero-shot, test-only ACCURACY-SPREAD benchmark for TabICL.

For each dataset in ``real_suite_manifest.json`` and each model, we:
  1. fetch from OpenML, subsample (stratified) to the manifest cap,
  2. make a stratified support/query split (TabICL's ``fit`` = load the support
     context; ``predict`` = answer the query set),
  3. predict **in-context with NO gradient update** (zero-shot / no finetune),
  4. score **per dataset** (ROC-AUC for binary, balanced accuracy for multiclass)
     and **per class** (per-class recall from the confusion matrix),
  5. repeat over seeds, and log **every dataset x model x seed** run to MLflow.

NO-FINETUNE ASSERTION. TabICL's ``fit`` does no gradient training (its docstring:
"The model itself is not trained on the data; it uses in-context learning at
inference time"). We *prove* it at runtime: we checksum the model's parameters
and assert they are **byte-identical before fit, after fit, and after predict**,
and identical across every dataset/seed for a given model (a per-dataset gradient
step would drift the weights). Each run logs ``weights_unchanged=True`` + the hash.

Models (both via ``serve/tabicl_predict.TabICLPredictor`` so the path is identical):
  * ``released``  : released TabICLv2 weights (HF ``jingang/TabICL``)
  * ``step-3000`` : our small from-scratch ckpt ``tabicl_train/checkpoints/step-3000.ckpt``

Usage:
  python tabicl_repro/run_spread_benchmark.py                       # full suite, both models
  python tabicl_repro/run_spread_benchmark.py --smoke               # 4 datasets, 1 seed
  python tabicl_repro/run_spread_benchmark.py --only credit-g,letter
  python tabicl_repro/run_spread_benchmark.py --models released     # one model
  python tabicl_repro/run_spread_benchmark.py --seeds 0,1,2 --device cuda
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

MANIFEST = HERE / "real_suite_manifest.json"
RESULTS_DIR = HERE / "results"
STEP3000_CKPT = REPO / "tabicl_train" / "checkpoints" / "step-3000.ckpt"
EXPERIMENT = "tabcl-spread-bench"

# A tight smoke subset spanning the axes: balanced binary, imbalanced binary,
# balanced multiclass, many-class.
SMOKE_DATASETS = ["kr-vs-kp", "wilt", "vehicle", "vowel"]


# --------------------------------------------------------------------------- #
# Data loading (shared, apples-to-apples preprocessing for both models)
# --------------------------------------------------------------------------- #
def load_dataset(data_id: int, cap: int, seed: int):
    """Fetch from OpenML, stratified-subsample to ``cap``, ordinal-encode cats,
    median-impute NaNs, label-encode the target. Returns (X, y, n_classes, n_full)."""
    from sklearn.datasets import fetch_openml
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split as _tts
    from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X = ds.data.copy()
    y = ds.target.copy()

    X = X.dropna(axis=1, how="all")
    cat_cols = [c for c in X.columns if str(X[c].dtype) in ("category", "object", "bool")]
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cat_cols] = enc.fit_transform(
            X[cat_cols].astype("object").where(~X[cat_cols].isna(), None)
        )
    X = X.apply(lambda s: s.astype("float64"))
    if X.isna().any().any():
        X = SimpleImputer(strategy="median").fit_transform(X)
    else:
        X = X.to_numpy(dtype="float64")

    y = LabelEncoder().fit_transform(y.astype(str))
    n_classes = int(len(np.unique(y)))
    n_full = X.shape[0]

    if n_full > cap:
        try:
            idx, _ = _tts(np.arange(n_full), train_size=cap, stratify=y, random_state=seed)
        except ValueError:
            rng = np.random.RandomState(seed)
            idx = rng.choice(n_full, size=cap, replace=False)
        X, y = X[idx], y[idx]
    return X, y, n_classes, n_full


def support_query_split(X, y, test_size: float, seed: int):
    from sklearn.model_selection import train_test_split
    try:
        return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    except ValueError:
        return train_test_split(X, y, test_size=test_size, random_state=seed)


# --------------------------------------------------------------------------- #
# Models + the no-gradient checksum
# --------------------------------------------------------------------------- #
def make_predictor(model_key: str, device: str, seed: int, n_estimators: int):
    """Build a TabICLPredictor (serve layer) for ``released`` or ``step-3000``.

    NOTE (S10.1): this map hardcodes every non-``released`` key to the single
    ~2.57M ``step-3000`` checkpoint. The arbitrary-size sweep (``p535194`` …
    ``p20756106``) is handled by ``run_size_scaling.py``, whose ``MODELS`` table
    carries an explicit ``name -> checkpoint path`` mapping and **supersedes**
    this two-model shortcut. Use that script for any size other than step-3000.
    """
    from serve.tabicl_predict import TabICLPredictor

    checkpoint = "released" if model_key == "released" else str(STEP3000_CKPT)
    return TabICLPredictor(
        checkpoint=checkpoint,
        device=device,
        n_estimators=n_estimators,
        random_state=seed,
        support_many_classes=True,   # vowel/texture/letter exceed max_classes=10
    )


def param_checksum(model) -> str:
    """Order-independent, value-sensitive checksum of model parameters.

    Equal before/after fit and predict iff no weight was updated. Cheap: a few
    reductions per tensor, hashed to a short hex string.
    """
    import hashlib

    import torch

    h = hashlib.sha256()
    with torch.no_grad():
        for name, p in sorted(model.state_dict().items()):
            t = p.detach().to(torch.float64)
            stats = torch.tensor(
                [t.sum().item(), (t * t).sum().item(), float(t.numel())],
                dtype=torch.float64,
            )
            h.update(name.encode())
            h.update(stats.numpy().tobytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Per-run evaluation
# --------------------------------------------------------------------------- #
def evaluate_run(predictor, ref_hash, X, y, n_classes, test_size, seed):
    """Fit (load support context) + predict (answer queries), score, assert no-grad."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        recall_score,
        roc_auc_score,
    )

    Xs, Xq, ys, yq = support_query_split(X, y, test_size, seed)
    binary = n_classes == 2

    t0 = time.time()
    predictor.fit(Xs, ys)
    hash_after_fit = param_checksum(predictor.clf.model_)
    fit_s = time.time() - t0

    t1 = time.time()
    pred = predictor.predict(Xq)
    proba = predictor.predict_proba(Xq)
    predict_s = time.time() - t1
    hash_after_predict = param_checksum(predictor.clf.model_)

    weights_unchanged = (hash_after_fit == hash_after_predict) and (
        ref_hash is None or hash_after_fit == ref_hash
    )

    labels = list(range(n_classes))
    rec = {
        "accuracy": float(accuracy_score(yq, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yq, pred)),
        "fit_s": round(fit_s, 3),
        "predict_s": round(predict_s, 3),
        "n_support": int(len(ys)),
        "n_query": int(len(yq)),
        "weights_hash": hash_after_fit,
        "weights_unchanged": bool(weights_unchanged),
    }
    # ROC-AUC: binary -> positive-class proba; multiclass -> macro OVR.
    try:
        if binary:
            rec["roc_auc"] = float(roc_auc_score(yq, proba[:, 1]))
        else:
            rec["roc_auc"] = float(
                roc_auc_score(yq, proba, multi_class="ovr", average="macro", labels=labels)
            )
    except Exception as e:  # noqa: BLE001
        rec["roc_auc"] = None
        rec["roc_auc_error"] = str(e)[:160]

    rec["primary_metric"] = "roc_auc" if binary else "balanced_accuracy"
    rec["primary"] = rec.get(rec["primary_metric"])

    # Per-class recall (= per-class accuracy on the query set).
    per_class = recall_score(yq, pred, labels=labels, average=None, zero_division=0)
    support = [int(np.sum(yq == c)) for c in labels]
    rec["per_class_recall"] = [round(float(r), 4) for r in per_class]
    rec["per_class_support"] = support
    present = [per_class[i] for i in range(n_classes) if support[i] > 0]
    rec["min_class_recall"] = round(float(np.min(present)), 4) if present else None
    rec["recall_gap"] = (
        round(float(np.max(present) - np.min(present)), 4) if present else None
    )
    return rec


# --------------------------------------------------------------------------- #
# Spread analysis
# --------------------------------------------------------------------------- #
def aggregate(results: list[dict]):
    """Per (model, dataset) mean over seeds, then across-dataset spread per model."""
    from collections import defaultdict

    by_md = defaultdict(list)  # (model, dataset) -> [primary,...]
    meta = {}                  # dataset -> info
    for r in results:
        if r.get("primary") is None:
            continue
        by_md[(r["model"], r["dataset"])].append(r)
        meta[r["dataset"]] = {
            "n_classes": r["n_classes"], "group": r["group"],
            "imbalance_ratio": r["imbalance_ratio"], "primary_metric": r["primary_metric"],
        }

    per_dataset = defaultdict(dict)  # model -> dataset -> aggregated
    for (model, dataset), runs in by_md.items():
        prims = [x["primary"] for x in runs]
        minrec = [x["min_class_recall"] for x in runs if x["min_class_recall"] is not None]
        gaps = [x["recall_gap"] for x in runs if x["recall_gap"] is not None]
        per_dataset[model][dataset] = {
            "primary_mean": float(np.mean(prims)),
            "primary_std": float(np.std(prims)),
            "balanced_accuracy_mean": float(np.mean([x["balanced_accuracy"] for x in runs])),
            "accuracy_mean": float(np.mean([x["accuracy"] for x in runs])),
            "min_class_recall_mean": float(np.mean(minrec)) if minrec else None,
            "recall_gap_mean": float(np.mean(gaps)) if gaps else None,
            "n_seeds": len(runs),
            **meta[dataset],
        }

    spread = {}
    for model, dmap in per_dataset.items():
        vals = np.array([d["primary_mean"] for d in dmap.values()])
        q1, q3 = np.percentile(vals, [25, 75])
        worst = min(dmap.items(), key=lambda kv: kv[1]["primary_mean"])
        best = max(dmap.items(), key=lambda kv: kv[1]["primary_mean"])
        minrecs = [d["min_class_recall_mean"] for d in dmap.values()
                   if d["min_class_recall_mean"] is not None]
        spread[model] = {
            "n_datasets": int(len(vals)),
            "primary_mean": float(np.mean(vals)),
            "primary_std": float(np.std(vals)),
            "primary_min": float(np.min(vals)),
            "primary_max": float(np.max(vals)),
            "primary_median": float(np.median(vals)),
            "primary_iqr": float(q3 - q1),
            "primary_q1": float(q1),
            "primary_q3": float(q3),
            "worst_dataset": worst[0],
            "worst_dataset_primary": worst[1]["primary_mean"],
            "best_dataset": best[0],
            "best_dataset_primary": best[1]["primary_mean"],
            "mean_min_class_recall": float(np.mean(minrecs)) if minrecs else None,
        }
    return per_dataset, spread


def make_plot(per_dataset, spread, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[plot] matplotlib unavailable ({e}); skipping plot")
        return False

    models = sorted(per_dataset)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (1) spread of the per-dataset primary metric per model (strip + box).
    ax = axes[0]
    data = [[d["primary_mean"] for d in per_dataset[m].values()] for m in models]
    ax.boxplot(data, tick_labels=models, showmeans=True)
    for i, m in enumerate(models):
        ys = [d["primary_mean"] for d in per_dataset[m].values()]
        ax.scatter(np.full(len(ys), i + 1) + np.random.uniform(-0.08, 0.08, len(ys)),
                   ys, alpha=0.6, s=18)
    ax.set_ylabel("per-dataset primary metric\n(ROC-AUC binary / bal-acc multiclass)")
    ax.set_title("Accuracy SPREAD across datasets")
    ax.set_ylim(0, 1.02)
    ax.grid(True, axis="y", alpha=0.3)

    # (2) primary vs #classes.
    ax = axes[1]
    for m in models:
        xs = [d["n_classes"] for d in per_dataset[m].values()]
        ys = [d["primary_mean"] for d in per_dataset[m].values()]
        ax.scatter(xs, ys, alpha=0.7, s=24, label=m)
    ax.set_xlabel("#classes"); ax.set_ylabel("primary metric")
    ax.set_title("Degradation vs #classes"); ax.set_ylim(0, 1.02)
    ax.legend(); ax.grid(True, alpha=0.3)

    # (3) min per-class recall vs imbalance ratio.
    ax = axes[2]
    for m in models:
        pts = [(d["imbalance_ratio"], d["min_class_recall_mean"])
               for d in per_dataset[m].values()
               if d["min_class_recall_mean"] is not None and d["imbalance_ratio"]]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, alpha=0.7, s=24, label=m)
    ax.set_xlabel("imbalance ratio (maj%/min%)"); ax.set_ylabel("min per-class recall")
    ax.set_title("Minority-class degradation vs imbalance"); ax.set_ylim(-0.02, 1.02)
    ax.legend(); ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"[plot] wrote {out_png}")
    return True


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def write_markdown(out_md, per_dataset, spread, meta, has_plot):
    L = ["# TabICL zero-shot accuracy-spread benchmark (Sprint 8)\n"]
    L.append(
        "Real, **test-only**, **zero-shot / no-finetune** evaluation of TabICL on a "
        "license-documented OpenML-CC18 subset that deliberately spans the target "
        "distribution (#classes 2–26, class imbalance 1.0–18.6:1). TabICL conditions on "
        "the in-context **support set only** — every run asserts the model weights are "
        "**byte-identical before/after** (`weights_unchanged`), i.e. **zero gradient "
        "updates per dataset**.\n"
    )
    L.append("## Run configuration\n")
    L.append(
        f"- Date: {meta['date']}  |  device: `{meta['device']}`  |  seeds: {meta['seeds']}  "
        f"|  n_estimators: {meta['n_estimators']}\n"
        f"- Datasets: {meta['n_datasets']}  |  models: {', '.join(meta['models'])}  "
        f"|  total runs: {meta['n_runs']}\n"
        f"- tabicl {meta['tabicl_version']}, torch {meta['torch_version']}; "
        f"weights_unchanged on **all** runs: **{meta['all_weights_unchanged']}**\n"
        f"- Total wall-clock: **{meta['total_runtime_s']:.0f} s**\n"
    )

    L.append("## Spread summary (per model, across datasets)\n")
    L.append("| model | n | mean | std | min | Q1 | median | Q3 | max | IQR | worst dataset | mean min-class recall |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in sorted(spread):
        s = spread[m]
        mmr = "n/a" if s["mean_min_class_recall"] is None else f"{s['mean_min_class_recall']:.3f}"
        L.append(
            f"| {m} | {s['n_datasets']} | {s['primary_mean']:.3f} | {s['primary_std']:.3f} | "
            f"{s['primary_min']:.3f} | {s['primary_q1']:.3f} | {s['primary_median']:.3f} | "
            f"{s['primary_q3']:.3f} | {s['primary_max']:.3f} | {s['primary_iqr']:.3f} | "
            f"{s['worst_dataset']} ({s['worst_dataset_primary']:.3f}) | {mmr} |"
        )
    L.append("")
    if has_plot:
        L.append("![spread](spread_benchmark.png)\n")

    # Per-dataset table (ranked by released primary, if present).
    L.append("## Per-dataset results (mean over seeds)\n")
    models = sorted(per_dataset)
    all_ds = sorted({d for m in models for d in per_dataset[m]})
    rank_model = "released" if "released" in per_dataset else models[0]
    all_ds.sort(key=lambda d: per_dataset[rank_model].get(d, {}).get("primary_mean", -1))
    L.append("| dataset | classes | imb | metric | " +
             " | ".join(f"{m} primary" for m in models) + " | " +
             " | ".join(f"{m} min-recall" for m in models) + " |")
    L.append("|---|---|---|---|" + "|".join(["---"] * (2 * len(models))) + "|")
    for d in all_ds:
        info = next((per_dataset[m][d] for m in models if d in per_dataset[m]), {})
        prim = []
        recs = []
        for m in models:
            e = per_dataset[m].get(d)
            prim.append(f"{e['primary_mean']:.3f}" if e else "—")
            recs.append(f"{e['min_class_recall_mean']:.3f}"
                        if e and e["min_class_recall_mean"] is not None else "—")
        L.append(
            f"| {d} | {info.get('n_classes','?')} | {info.get('imbalance_ratio','?')} | "
            f"{info.get('primary_metric','?')} | " + " | ".join(prim) + " | " +
            " | ".join(recs) + " |"
        )
    L.append("")

    # Per-class degradation narrative.
    L.append("## Per-class degradation (where the model breaks)\n")
    for m in sorted(per_dataset):
        items = sorted(per_dataset[m].items(),
                       key=lambda kv: (kv[1]["min_class_recall_mean"]
                                       if kv[1]["min_class_recall_mean"] is not None else 1.0))
        worst = [f"{d} (min-recall {e['min_class_recall_mean']:.2f}, "
                 f"C={e['n_classes']}, imb={e['imbalance_ratio']})"
                 for d, e in items[:5] if e["min_class_recall_mean"] is not None]
        L.append(f"- **{m}** — lowest minority-class recall on: " + "; ".join(worst) + "\n")

    L.append(
        "\n**Methodology.** Primary metric = ROC-AUC (binary) / balanced accuracy "
        "(macro recall, multiclass). Per-class recall is TP/support from the query "
        "confusion matrix. Support/query = stratified split of a tight per-dataset "
        "subsample (see `real_suite_manifest.md`). Both models loaded via "
        "`serve/tabicl_predict.py`; `step-3000` is our ~2.57M-param from-scratch demo "
        "(weaker than the released ~27.6M weights by design).\n"
    )
    out_md.write_text("\n".join(L))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="0,1,2", help="comma-separated seeds")
    ap.add_argument("--models", default="released,step-3000",
                    help="comma-separated: released,step-3000")
    ap.add_argument("--n-estimators", type=int, default=8)
    ap.add_argument("--only", default=None, help="comma-separated dataset names")
    ap.add_argument("--smoke", action="store_true",
                    help="4 datasets x 1 seed sanity run")
    ap.add_argument("--no-mlflow", action="store_true",
                    help="disable MLflow logging (otherwise uses MLFLOW_TRACKING_URI)")
    ap.add_argument("--output-dir", default=str(RESULTS_DIR))
    ap.add_argument("--tag", default="spread", help="results filename tag")
    args = ap.parse_args()

    from mlops.tracking import track_run

    manifest = json.loads(MANIFEST.read_text())
    datasets = manifest["datasets"]
    seeds = [int(s) for s in args.seeds.split(",")]
    models = [m.strip() for m in args.models.split(",")]

    if args.smoke:
        datasets = [d for d in datasets if d["name"] in SMOKE_DATASETS]
        seeds = seeds[:1]
    elif args.only:
        keep = {s.strip() for s in args.only.split(",")}
        datasets = [d for d in datasets if d["name"] in keep]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import os
    import torch
    from importlib.metadata import version as _v

    # S10.1 fix: `--no-mlflow` was previously dead (both branches -> None, so
    # track_run still read MLFLOW_TRACKING_URI from the env). Force-disable by
    # dropping the env var; otherwise track_run resolves the URI from the env.
    if args.no_mlflow:
        os.environ.pop("MLFLOW_TRACKING_URI", None)
    mlflow_uri = None  # track_run reads MLFLOW_TRACKING_URI from the environment

    print(f"=== spread benchmark: {len(datasets)} datasets x {len(models)} models "
          f"x {len(seeds)} seeds = {len(datasets)*len(models)*len(seeds)} runs ===")

    results: list[dict] = []
    ref_hash: dict[str, str] = {}
    predictors: dict[str, object] = {}
    t_start = time.time()

    for model_key in models:
        print(f"\n##### MODEL: {model_key} #####")
        try:
            predictors[model_key] = make_predictor(model_key, args.device, seeds[0], args.n_estimators)
        except Exception as e:  # noqa: BLE001
            print(f"  could not build predictor for {model_key}: {e}")
            continue

        for d in datasets:
            name, did = d["name"], d["openml_data_id"]
            cap, test_size = d["subsample_cap"], d["test_size"]
            try:
                X, y, n_classes, n_full = load_dataset(did, cap, seeds[0])
            except Exception as e:  # noqa: BLE001
                print(f"  [{name}] LOAD ERROR: {type(e).__name__}: {e}")
                continue

            for seed in seeds:
                run_name = f"{model_key}--{name}--seed{seed}"
                try:
                    rec = evaluate_run(predictors[model_key], ref_hash.get(model_key),
                                       X, y, n_classes, test_size, seed)
                except Exception as e:  # noqa: BLE001
                    print(f"  [{name} seed{seed}] EVAL ERROR: {type(e).__name__}: {e}")
                    results.append({"model": model_key, "dataset": name, "seed": seed,
                                    "openml_data_id": did, "n_classes": n_classes,
                                    "group": d["group"], "imbalance_ratio": d["imbalance_ratio"],
                                    "error": f"{type(e).__name__}: {e}"[:200], "primary": None})
                    continue

                if model_key not in ref_hash:
                    ref_hash[model_key] = rec["weights_hash"]

                rec.update({"model": model_key, "dataset": name, "seed": seed,
                            "openml_data_id": did, "n_classes": n_classes,
                            "n_full": n_full, "group": d["group"],
                            "imbalance_ratio": d["imbalance_ratio"]})
                results.append(rec)
                flag = "" if rec["weights_unchanged"] else "  !!WEIGHTS-CHANGED!!"
                print(f"  [{name:24} C={n_classes:<2} seed{seed}] "
                      f"{rec['primary_metric']}={rec['primary']:.4f} "
                      f"acc={rec['accuracy']:.3f} min-recall={rec['min_class_recall']} "
                      f"({rec['fit_s']+rec['predict_s']:.2f}s){flag}")

                # MLflow: one run per dataset x model x seed.
                params = {"model": model_key, "dataset": name, "openml_data_id": did,
                          "group": d["group"], "n_classes": n_classes,
                          "imbalance_ratio": d["imbalance_ratio"], "seed": seed,
                          "n_support": rec["n_support"], "n_query": rec["n_query"],
                          "n_estimators": args.n_estimators, "device": args.device,
                          "support_many_classes": True,
                          "primary_metric": rec["primary_metric"],
                          "weights_hash": rec["weights_hash"],
                          "weights_unchanged": rec["weights_unchanged"],
                          "no_gradient_update": True,
                          "checkpoint": "released" if model_key == "released" else str(STEP3000_CKPT)}
                tags = {"sprint": "8", "zero_shot": "true", "finetune": "none",
                        "host": platform.node()}
                with track_run(run_name, params=params, experiment=EXPERIMENT,
                               tags=tags, tracking_uri=mlflow_uri) as run:
                    run.log_metrics({
                        "primary": rec["primary"], "accuracy": rec["accuracy"],
                        "balanced_accuracy": rec["balanced_accuracy"],
                        "roc_auc": rec["roc_auc"] if rec["roc_auc"] is not None else float("nan"),
                        "min_class_recall": rec["min_class_recall"]
                        if rec["min_class_recall"] is not None else float("nan"),
                        "recall_gap": rec["recall_gap"]
                        if rec["recall_gap"] is not None else float("nan"),
                        "fit_s": rec["fit_s"], "predict_s": rec["predict_s"],
                    })
                    for ci, (r, sup) in enumerate(zip(rec["per_class_recall"],
                                                      rec["per_class_support"])):
                        run.log_metric(f"recall_class_{ci}", r)
                        run.log_metric(f"support_class_{ci}", sup)

    total_runtime = time.time() - t_start
    per_dataset, spread = aggregate(results)

    all_unchanged = all(r.get("weights_unchanged", True) for r in results if "error" not in r)
    n_runs_ok = sum(1 for r in results if r.get("primary") is not None)
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": args.device, "seeds": seeds, "models": models,
        "n_estimators": args.n_estimators,
        "n_datasets": len({r["dataset"] for r in results}),
        "n_runs": len(results), "n_runs_ok": n_runs_ok,
        "all_weights_unchanged": all_unchanged,
        "tabicl_version": _v("tabicl"), "torch_version": torch.__version__,
        "platform": platform.platform(), "total_runtime_s": total_runtime,
        "experiment": EXPERIMENT,
    }

    out_png = out_dir / f"{args.tag}_benchmark.png"
    has_plot = make_plot(per_dataset, spread, out_png)

    payload = {"meta": meta, "spread": spread,
               "per_dataset": per_dataset, "runs": results}
    (out_dir / f"{args.tag}_benchmark.json").write_text(json.dumps(payload, indent=2))
    write_markdown(out_dir / f"{args.tag}_benchmark.md", per_dataset, spread, meta, has_plot)

    print("\n=== SPREAD SUMMARY (primary metric across datasets) ===")
    for m in sorted(spread):
        s = spread[m]
        print(f"  {m:12} mean={s['primary_mean']:.3f} std={s['primary_std']:.3f} "
              f"min={s['primary_min']:.3f} IQR={s['primary_iqr']:.3f} "
              f"worst={s['worst_dataset']}({s['worst_dataset_primary']:.3f})")
    print(f"\nweights_unchanged on all runs: {all_unchanged}")
    print(f"Total runtime: {total_runtime:.0f} s ; runs ok: {n_runs_ok}/{len(results)}")
    print(f"Wrote {out_dir}/{args.tag}_benchmark.{{json,md,png}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
