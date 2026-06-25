#!/usr/bin/env python
"""Log the Sprint-5 RAG retrieval ablation (eval/results/metrics.json) to MLflow.

This is the one TabCL eval that was not yet tracked. It logs **from the existing
artifacts** (no re-eval): one run per ablation config carrying the aggregate
retrieval metrics, plus a summary run carrying the TabICL-channel (iv−iii) paired
deltas / bootstrap CIs / sign-test p-values from `significance_stats.json`.

Run (with the node1 tunnel up — `make mlflow`)::

    export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
    python eval/log_metrics_mlflow.py

Idempotent: a run whose name already exists in the experiment is skipped, so the
script is safe to re-run. If MLFLOW_TRACKING_URI is unset it no-ops (per
`mlops.tracking.track_run`).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mlops.tracking import track_run  # noqa: E402

EXPERIMENT = "tabcl-rag-eval"
METRICS_JSON = REPO / "eval" / "results" / "metrics.json"
STATS_JSON = REPO / "tabicl_repro" / "results" / "significance_stats.json"
BUILD_STATS_JSON = REPO / "rag" / "index" / "tabcl_lancedb" / "build_stats.json"

# Corpus-version tag. Suffixing run names with this lets a re-eval on a regenerated
# corpus (e.g. the S11 value-coherence rebuild, ~7,492 rows) log as DISTINCT runs
# instead of being skipped by the idempotency guard, while staying comparable to
# the prior baseline. Override with RAG_EVAL_CORPUS=... when the corpus changes.
CORPUS = os.environ.get("RAG_EVAL_CORPUS", "s11")

AGG_KEYS = [
    "precision@5", "precision@10", "recall@5", "recall@10",
    "mrr@10", "ndcg@5", "ndcg@10", "hit@10",
    "mean_latency_s", "median_latency_s",
]


def _existing_run_names(uri: str) -> set[str]:
    """Names already logged in EXPERIMENT (so re-runs don't duplicate)."""
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        exp = mlflow.get_experiment_by_name(EXPERIMENT)
        if exp is None:
            return set()
        df = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=1000)
        if df is None or len(df) == 0 or "tags.mlflow.runName" not in df:
            return set()
        return set(df["tags.mlflow.runName"].dropna().tolist())
    except Exception as e:  # pragma: no cover
        print(f"[s5-mlflow] could not list existing runs ({e}); proceeding.")
        return set()


def main() -> int:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        print("[s5-mlflow] MLFLOW_TRACKING_URI unset — nothing logged (no-op). "
              "Run `make mlflow` first.")
        return 0

    metrics = json.loads(METRICS_JSON.read_text())
    stats = json.loads(STATS_JSON.read_text()) if STATS_JSON.exists() else {}

    existing = _existing_run_names(uri)
    n_rows = "?"
    try:
        n_rows = json.loads(BUILD_STATS_JSON.read_text()).get("rows", "?")
    except Exception:
        pass
    common_tags = {
        "study": "S5_rag_ablation",
        "phase": "eval",
        "host": "node1",
        "git_commit": "n/a (not a git repo)",
        "index": f"rag/index/tabcl_lancedb ({n_rows} rows)",
        "corpus": CORPUS,
        "ground_truth": "programmatic (eval/queries.py)",
        "source_artifact": "eval/results/metrics.json",
    }
    n_queries = len(metrics["query_set"])
    logged = []

    # ---- one run per ablation config ----
    for cfg, agg in metrics["aggregate"].items():
        run_name = f"rag-eval--{cfg}--{CORPUS}"
        if run_name in existing:
            print(f"[s5-mlflow] skip existing run {run_name!r}")
            continue
        cfgspec = metrics["configs"].get(cfg, {})
        params = {
            "config": cfg,
            "retrieval_mode": cfgspec.get("retrieval_mode"),
            "use_tabicl": cfgspec.get("use_tabicl"),
            "use_reranker": cfgspec.get("use_reranker"),
            "apply_filters": cfgspec.get("apply_filters", True),
            "k_retrieve": metrics["k_retrieve"],
            "candidate_k": metrics["candidate_k"],
            "n_queries": n_queries,
            "desc": metrics["config_desc"].get(cfg, ""),
        }
        with track_run(run_name, params=params, experiment=EXPERIMENT,
                       tags=common_tags, tracking_uri=uri) as run:
            run.log_metrics({k: float(agg[k]) for k in AGG_KEYS if k in agg})
            run.log_artifact(str(METRICS_JSON), artifact_path="eval")
        logged.append((run_name, run.run_id))

    # ---- summary run: TabICL channel (iv - iii) significance ----
    sname = "rag-eval-summary"
    s5 = stats.get("S5_tabicl_channel_iv_vs_iii", {})
    if sname in existing:
        print(f"[s5-mlflow] skip existing run {sname!r}")
    elif s5:
        params = {
            "comparison": "iv_hybrid_tabicl − iii_hybrid (TabICL channel)",
            "n_queries": s5.get("n_queries", n_queries),
            "bootstrap_B": stats.get("_meta", {}).get("bootstrap_B"),
            "conclusion": "no detectable lift — all Δ CIs include 0; sign tests n.s.",
        }
        with track_run(sname, params=params, experiment=EXPERIMENT,
                       tags={**common_tags, "comparison": "iv_minus_iii"},
                       tracking_uri=uri) as run:
            flat = {}
            for mk, d in s5.get("metrics", {}).items():
                tag = mk.replace("@", "_at_").replace(".", "_")
                flat[f"iii__{tag}"] = d["iii_mean"]
                flat[f"iv__{tag}"] = d["iv_mean"]
                flat[f"delta__{tag}"] = d["delta_mean"]
                flat[f"delta_ci_lo__{tag}"] = d["ci_lo"]
                flat[f"delta_ci_hi__{tag}"] = d["ci_hi"]
                flat[f"sign_p__{tag}"] = d["sign_test"]["p"]
            run.log_metrics({k: float(v) for k, v in flat.items()})
            run.log_artifact(str(STATS_JSON), artifact_path="stats")
        logged.append((sname, run.run_id))

    print(f"\n[s5-mlflow] experiment={EXPERIMENT!r}  logged {len(logged)} run(s):")
    for name, rid in logged:
        print(f"  {name}  run_id={rid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
