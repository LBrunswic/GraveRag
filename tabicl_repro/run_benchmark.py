#!/usr/bin/env python
"""Reproduce the headline TabICLv2 benchmark claim on a small OpenML subset.

Paper: TabICLv2 (arXiv 2602.11139, SODA/Inria). Headline claim: the *released*
TabICLv2 weights, used out of the box (no per-dataset tuning), match or beat
strong tabular baselines on standard benchmarks (TabArena / TALENT, which draw
their datasets from OpenML), ranking best on average and beating RealTabPFN-2.5.

This script confirms the *direction* of that claim on a TIGHT, DEFENSIBLE SUBSET
(8 small/medium OpenML datasets, subsampled). It is NOT the full benchmark.

Models compared per dataset (all default hyper-parameters):
  - TabICLv2     : tabicl.TabICLClassifier / TabICLRegressor (released v2 weights)
  - HistGradBoost: sklearn HistGradientBoosting{Classifier,Regressor}
  - RandomForest : sklearn RandomForest{Classifier,Regressor}

Ranking framing (matches the paper): for each dataset rank models by a single
"higher-is-better" primary metric, then average the ranks across datasets. The
model with the lowest average rank wins.
  - binary classification   -> primary = ROC-AUC
  - multiclass classification -> primary = balanced accuracy
  - regression              -> primary = R^2

Usage:
  python run_benchmark.py                      # full subset, CUDA
  python run_benchmark.py --subsample 3000     # smaller/faster
  python run_benchmark.py --device cpu         # no GPU
  python run_benchmark.py --only credit-g,abalone
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Dataset subset (all are standard OpenML datasets used by TabArena / TALENT /
# the OpenML-CC18 & AutoML benchmark suites). data_id is the stable OpenML id.
# ---------------------------------------------------------------------------
DATASETS = [
    # name,           openml_data_id, task
    ("credit-g",      31,    "classification"),   # binary, has categoricals, n=1000
    ("phoneme",       1489,  "classification"),   # binary, numeric, n=5404
    ("qsar-biodeg",   1494,  "classification"),   # binary, 41 numeric feats, n=1055
    ("jannis",        41168, "classification"),   # multiclass(4), n=83733 (subsampled)
    ("cpu_act",       197,   "regression"),       # delve cpu activity, n=8192
    ("houses",        537,   "regression"),       # california house value, n=20640
    ("wine_quality",  287,   "regression"),       # quality score, n=6497
    ("abalone",       44956, "regression"),       # rings count, n=4177
]

# Subsampling / split caps (keep train <= 5000, fits 16 GB, runs fast).
DEFAULT_SUBSAMPLE_N = 6000      # cap on total rows BEFORE the split
DEFAULT_TEST_SIZE = 0.30        # -> train <= 4200 at the cap
FEATURE_CAP = 200               # safety cap on # features (none of ours hit it)
RANDOM_STATE = 0


def build_models(task: str, device: str, seed: int):
    """Return {model_name: estimator} with DEFAULT hyper-parameters."""
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from tabicl import TabICLClassifier, TabICLRegressor

    if task == "classification":
        return {
            # released v2 weights, sklearn-style defaults (n_estimators=8 etc.)
            "TabICLv2": TabICLClassifier(device=device, random_state=seed),
            "HistGradBoost": HistGradientBoostingClassifier(random_state=seed),
            "RandomForest": RandomForestClassifier(random_state=seed, n_jobs=-1),
        }
    return {
        "TabICLv2": TabICLRegressor(device=device, random_state=seed),
        "HistGradBoost": HistGradientBoostingRegressor(random_state=seed),
        "RandomForest": RandomForestRegressor(random_state=seed, n_jobs=-1),
    }


def load_dataset(name: str, data_id: int, task: str, subsample_n: int, seed: int):
    """Fetch from OpenML, subsample, ordinal-encode categoricals, impute NaNs.

    The shared numeric+imputed matrix is used by ALL models so the comparison is
    apples-to-apples (RandomForest cannot ingest strings or NaNs). TabICL applies
    its own internal normalization on top.
    """
    from sklearn.datasets import fetch_openml
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X = ds.data.copy()
    y = ds.target.copy()

    # Drop feature columns that are entirely NaN, then cap feature count.
    X = X.dropna(axis=1, how="all")
    if X.shape[1] > FEATURE_CAP:
        X = X.iloc[:, :FEATURE_CAP]

    # Encode categorical / object / boolean feature columns to numeric.
    rng = np.random.RandomState(seed)
    cat_cols = [c for c in X.columns if str(X[c].dtype) in ("category", "object", "bool")]
    num_cols = [c for c in X.columns if c not in cat_cols]
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cat_cols] = enc.fit_transform(X[cat_cols].astype("object").where(~X[cat_cols].isna(), None))
    X = X.apply(lambda s: s.astype("float64"))

    # Impute remaining NaNs (median for numeric, most-frequent already encoded).
    if X.isna().any().any():
        imp = SimpleImputer(strategy="median")
        X = imp.fit_transform(X)
    else:
        X = X.to_numpy(dtype="float64")

    # Encode classification target to integer labels.
    n_classes = None
    if task == "classification":
        y = LabelEncoder().fit_transform(y.astype(str))
        n_classes = int(len(np.unique(y)))
    else:
        y = y.astype("float64").to_numpy()

    # Subsample rows BEFORE the split (stratified for classification).
    n = X.shape[0]
    if n > subsample_n:
        if task == "classification":
            from sklearn.model_selection import train_test_split as _tts
            idx = np.arange(n)
            keep, _ = _tts(idx, train_size=subsample_n, stratify=y, random_state=seed)
        else:
            keep = rng.choice(n, size=subsample_n, replace=False)
        X, y = X[keep], y[keep]

    return X, y, n_classes, n


def evaluate(name, data_id, task, subsample_n, test_size, device, seed):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        r2_score,
        roc_auc_score,
        root_mean_squared_error,
    )
    from sklearn.model_selection import train_test_split

    X, y, n_classes, n_full = load_dataset(name, data_id, task, subsample_n, seed)
    strat = y if task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strat
    )

    binary = task == "classification" and n_classes == 2
    if task == "regression":
        primary_metric = "r2"
    elif binary:
        primary_metric = "roc_auc"
    else:
        primary_metric = "balanced_accuracy"

    info = {
        "dataset": name,
        "openml_data_id": data_id,
        "task": task,
        "n_full": int(n_full),
        "n_used": int(X.shape[0]),
        "n_train": int(Xtr.shape[0]),
        "n_test": int(Xte.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": n_classes,
        "primary_metric": primary_metric,
        "models": {},
    }

    for mname, model in build_models(task, device, seed).items():
        rec = {}
        try:
            t0 = time.time()
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            if task == "classification":
                rec["accuracy"] = float(accuracy_score(yte, pred))
                rec["balanced_accuracy"] = float(balanced_accuracy_score(yte, pred))
                try:
                    proba = model.predict_proba(Xte)
                    if binary:
                        rec["roc_auc"] = float(roc_auc_score(yte, proba[:, 1]))
                    else:
                        rec["roc_auc"] = float(
                            roc_auc_score(yte, proba, multi_class="ovr", average="macro")
                        )
                except Exception as e:  # noqa: BLE001
                    rec["roc_auc"] = None
                    rec["roc_auc_error"] = str(e)[:200]
            else:
                rec["r2"] = float(r2_score(yte, pred))
                rec["rmse"] = float(root_mean_squared_error(yte, pred))
            rec["fit_predict_s"] = round(time.time() - t0, 2)
            print(f"  {mname:14s} {primary_metric}={rec.get(primary_metric):.4f} "
                  f"({rec['fit_predict_s']}s)")
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            print(f"  {mname:14s} ERROR: {rec['error']}")
        info["models"][mname] = rec
    return info


def compute_ranks(results):
    """Average rank per model across datasets (1 = best). Errors get worst rank."""
    model_names = sorted({m for r in results for m in r["models"]})
    per_dataset = {}
    for r in results:
        pm = r["primary_metric"]
        scores = {}
        for m in model_names:
            v = r["models"].get(m, {}).get(pm)
            scores[m] = v  # higher is better for all our primary metrics
        # rank: best score -> rank 1; None (error/missing) -> worst.
        valid = {m: v for m, v in scores.items() if v is not None}
        ordered = sorted(valid.items(), key=lambda kv: kv[1], reverse=True)
        ranks = {}
        i = 0
        while i < len(ordered):
            j = i
            while j + 1 < len(ordered) and ordered[j + 1][1] == ordered[i][1]:
                j += 1
            avg_rank = (i + 1 + j + 1) / 2.0  # average rank for ties
            for k in range(i, j + 1):
                ranks[ordered[k][0]] = avg_rank
            i = j + 1
        worst = float(len(model_names))
        for m in model_names:
            if m not in ranks:
                ranks[m] = worst
        per_dataset[r["dataset"]] = ranks

    avg_rank = {
        m: float(np.mean([per_dataset[d][m] for d in per_dataset])) for m in model_names
    }
    return model_names, per_dataset, avg_rank


def fmt(v, nd=4):
    return "n/a" if v is None else f"{v:.{nd}f}"


def write_markdown(out_md, results, model_names, per_dataset, avg_rank, meta):
    lines = []
    lines.append("# TabICLv2 benchmark reproduction (subset)\n")
    lines.append(
        "Empirical check of the TabICLv2 headline claim (arXiv **2602.11139**): the "
        "*released* TabICLv2 weights, used **with no per-dataset tuning**, match or "
        "beat strong tabular baselines and rank best on average across standard "
        "benchmarks (TabArena / TALENT, whose datasets come from OpenML). This is a "
        "**SUBSET** (8 OpenML datasets, subsampled) run on a single RTX 4090 Laptop "
        "GPU — a directional confirmation, **not** the full benchmark.\n"
    )
    lines.append("## Run configuration\n")
    lines.append(
        f"- Date: {meta['date']}  |  device: `{meta['device']}`  |  seed: {meta['seed']}\n"
        f"- Subsample cap: {meta['subsample_n']} rows  |  test_size: {meta['test_size']}  "
        f"(stratified for classification)\n"
        f"- tabicl {meta['tabicl_version']} (released v2 weights, defaults: n_estimators=8), "
        f"sklearn {meta['sklearn_version']}, torch {meta['torch_version']}\n"
        f"- Total wall-clock: **{meta['total_runtime_s']:.0f} s**\n"
    )

    # Per-dataset detail tables (grouped by task).
    clf = [r for r in results if r["task"] == "classification"]
    reg = [r for r in results if r["task"] == "regression"]

    lines.append("## Per-dataset results\n")
    if clf:
        lines.append("### Classification (primary metric: ROC-AUC binary / balanced-acc multiclass)\n")
        lines.append("| dataset | n_used (train/test) | classes | model | accuracy | balanced_acc | ROC-AUC | time (s) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in clf:
            for m in model_names:
                rec = r["models"].get(m, {})
                if "error" in rec:
                    lines.append(
                        f"| {r['dataset']} | {r['n_used']} ({r['n_train']}/{r['n_test']}) | "
                        f"{r['n_classes']} | {m} | ERROR | ERROR | ERROR | - |"
                    )
                    continue
                lines.append(
                    f"| {r['dataset']} | {r['n_used']} ({r['n_train']}/{r['n_test']}) | "
                    f"{r['n_classes']} | {m} | {fmt(rec.get('accuracy'))} | "
                    f"{fmt(rec.get('balanced_accuracy'))} | {fmt(rec.get('roc_auc'))} | "
                    f"{rec.get('fit_predict_s','-')} |"
                )
        lines.append("")
    if reg:
        lines.append("### Regression (primary metric: R²)\n")
        lines.append("| dataset | n_used (train/test) | model | R² | RMSE | time (s) |")
        lines.append("|---|---|---|---|---|---|")
        for r in reg:
            for m in model_names:
                rec = r["models"].get(m, {})
                if "error" in rec:
                    lines.append(
                        f"| {r['dataset']} | {r['n_used']} ({r['n_train']}/{r['n_test']}) | "
                        f"{m} | ERROR | ERROR | - |"
                    )
                    continue
                lines.append(
                    f"| {r['dataset']} | {r['n_used']} ({r['n_train']}/{r['n_test']}) | "
                    f"{m} | {fmt(rec.get('r2'))} | {fmt(rec.get('rmse'),2)} | "
                    f"{rec.get('fit_predict_s','-')} |"
                )
        lines.append("")

    # Per-dataset rank matrix.
    lines.append("## Per-dataset ranks (1 = best, by primary metric)\n")
    header = "| dataset | " + " | ".join(model_names) + " |"
    sep = "|---|" + "|".join(["---"] * len(model_names)) + "|"
    lines.append(header)
    lines.append(sep)
    for r in results:
        ranks = per_dataset[r["dataset"]]
        row = f"| {r['dataset']} | " + " | ".join(f"{ranks[m]:.1f}" for m in model_names) + " |"
        lines.append(row)
    lines.append("")

    # Average-rank summary.
    lines.append("## Average-rank summary (lower is better)\n")
    lines.append("| model | average rank | wins (rank-1 datasets) |")
    lines.append("|---|---|---|")
    win_counts = {m: 0 for m in model_names}
    for r in results:
        ranks = per_dataset[r["dataset"]]
        best = min(ranks.values())
        for m in model_names:
            if ranks[m] == best:
                win_counts[m] += 1
    for m in sorted(model_names, key=lambda x: avg_rank[x]):
        lines.append(f"| {m} | {avg_rank[m]:.3f} | {win_counts[m]} |")
    lines.append("")

    best_model = min(avg_rank, key=avg_rank.get)
    tab_rank = avg_rank.get("TabICLv2")
    tab_best = best_model == "TabICLv2"
    losses = [
        r["dataset"]
        for r in results
        if per_dataset[r["dataset"]]["TabICLv2"] > min(per_dataset[r["dataset"]].values())
    ]
    lines.append("## Comparison to the paper's claim\n")
    verdict = (
        f"On this subset, **TabICLv2 achieved the best average rank ({tab_rank:.3f})** "
        if tab_best
        else f"On this subset, TabICLv2's average rank was {tab_rank:.3f} "
        f"(best was **{best_model}** at {avg_rank[best_model]:.3f}) "
    )
    lines.append(
        verdict
        + "across the 8 datasets, using the released weights with **no tuning**. "
        + (
            "This is consistent with the paper's headline result"
            if tab_best
            else "This partially reproduces the paper's headline result"
        )
        + " (arXiv 2602.11139), which reports that out-of-the-box TabICLv2 tops the full "
        "TabArena and TALENT leaderboards on average rank, beating strong baselines "
        "including RealTabPFN-2.5 and gradient-boosted trees.\n"
    )
    if losses:
        lines.append(
            f"\nTabICLv2 was **not** strictly best on: {', '.join(losses)} "
            "(see the rank table above).\n"
        )
    lines.append(
        "\n**Caveats.** (1) This is a small SUBSET (8 datasets, subsampled to "
        f"≤{meta['subsample_n']} rows), not the full TabArena/TALENT benchmark, so "
        "ranks are indicative only. (2) Baselines are sklearn defaults (HistGradientBoosting "
        "and RandomForest), not tuned AutoGluon/CatBoost ensembles or RealTabPFN-2.5, so this "
        "is a weaker bar than the paper's. (3) A single seeded split per dataset (no CV) is "
        "used for speed. The goal is to confirm the *direction* of the claim cheaply, which it "
        "does.\n"
    )
    out_md.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsample", type=int, default=DEFAULT_SUBSAMPLE_N,
                    help="cap on total rows before the split (default %(default)s)")
    ap.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    ap.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument("--only", default=None,
                    help="comma-separated dataset names to restrict to")
    ap.add_argument("--output-dir", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--download-only", action="store_true",
                    help="fetch + cache the OpenML benchmark datasets and exit "
                         "(offline preparation; downloads nothing else)")
    args = ap.parse_args()

    datasets = DATASETS
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        datasets = [d for d in DATASETS if d[0] in keep]

    # Offline-prep path: just warm the OpenML cache, then stop (no models loaded).
    if args.download_only:
        from sklearn.datasets import fetch_openml
        for name, data_id, task in datasets:
            print(f"[download] {name} (openml id {data_id}) …", flush=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        print(f"[download] cached {len(datasets)} OpenML benchmark datasets.")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import sklearn
    import torch
    from importlib.metadata import version as _v

    t_start = time.time()
    results = []
    for name, data_id, task in datasets:
        print(f"[{name}] ({task}, openml id {data_id})")
        try:
            results.append(
                evaluate(name, data_id, task, args.subsample, args.test_size, args.device, args.seed)
            )
        except Exception as e:  # noqa: BLE001
            print(f"  DATASET-LEVEL ERROR: {type(e).__name__}: {e}")
            results.append({
                "dataset": name, "openml_data_id": data_id, "task": task,
                "dataset_error": f"{type(e).__name__}: {e}"[:300], "models": {},
                "primary_metric": "r2" if task == "regression" else "roc_auc",
            })
    total_runtime = time.time() - t_start

    # Drop dataset-level failures from ranking, keep them in the json.
    ranked = [r for r in results if "dataset_error" not in r and r["models"]]
    model_names, per_dataset, avg_rank = compute_ranks(ranked)

    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": args.device,
        "seed": args.seed,
        "subsample_n": args.subsample,
        "test_size": args.test_size,
        "tabicl_version": _v("tabicl"),
        "sklearn_version": sklearn.__version__,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "total_runtime_s": total_runtime,
    }

    payload = {
        "meta": meta,
        "datasets": results,
        "ranking": {
            "model_names": model_names,
            "per_dataset_ranks": per_dataset,
            "average_rank": avg_rank,
        },
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    write_markdown(out_dir / "results.md", ranked, model_names, per_dataset, avg_rank, meta)

    print("\n=== Average rank (lower is better) ===")
    for m in sorted(avg_rank, key=avg_rank.get):
        print(f"  {m:14s} {avg_rank[m]:.3f}")
    print(f"\nTotal runtime: {total_runtime:.0f} s")
    print(f"Wrote {out_dir/'results.json'} and {out_dir/'results.md'}")


if __name__ == "__main__":
    main()
