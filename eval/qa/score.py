"""Run the ``/chat`` contract over the QA dataset and aggregate the reward.

Default is **in-process** (offline, no server): for each ``QAItem`` we call
``rag.chat.retrieve.build_retrieve_payload`` + ``rag.chat.generate.generate_answer``
exactly as ``serve.model_server`` would, then grade the resulting ``ChatResponse``
with ``eval.qa.reward.score_item``. ``--endpoint URL`` instead POSTs to a running
``/chat`` over HTTP.

Aggregates: mean ``combined_reward``, per-(answer_type / family / difficulty)
answer-correctness + source-F1, ``grounded_correct`` rate, and bootstrap CIs on the
headline means. Writes ``eval/qa/results/{predictions.jsonl,summary.json}`` and logs
one run per chat model/config to the MLflow experiment ``tabcl-qa-eval``
(idempotent, corpus-tagged — mirrors ``eval/log_metrics_mlflow.py``).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.qa.reward import W_ANSWER, W_SOURCE, score_item  # noqa: E402
from eval.qa.schema import QAItem, RewardResult  # noqa: E402

EXPERIMENT = "tabcl-qa-eval"
DEFAULT_MODEL = os.environ.get("TABCL_CHAT_MODEL", "llama3:latest")
RESULTS_DIR = REPO / "eval" / "qa" / "results"


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #
def load_dataset(path: str) -> list[QAItem]:
    with open(path) as fh:
        return [QAItem.from_dict(json.loads(ln)) for ln in fh if ln.strip()]


# --------------------------------------------------------------------------- #
# chat backends
# --------------------------------------------------------------------------- #
def _chat_inprocess(question: str, *, k: int, model: str, device: str,
                    use_reranker: bool, use_tabicl: bool, use_llm: bool) -> dict:
    from rag.chat.retrieve import build_retrieve_payload
    from rag.chat.generate import generate_answer
    from rag.chat.schemas import ChatReq

    retrieved = build_retrieve_payload(
        question, k=k, use_tabicl=use_tabicl, use_reranker=use_reranker,
        use_llm=use_llm, device=device,
    )
    req = ChatReq(question=question, k=k, model=model, use_tabicl=use_tabicl,
                  use_reranker=use_reranker, use_llm=use_llm)
    return generate_answer(req, retrieved, model=model, device=device)


def _chat_http(question: str, *, endpoint: str, k: int, model: str,
               use_reranker: bool, use_tabicl: bool, use_llm: bool) -> dict:
    import urllib.request

    body = json.dumps({"question": question, "k": k, "model": model,
                       "use_reranker": use_reranker, "use_tabicl": use_tabicl,
                       "use_llm": use_llm}).encode()
    url = endpoint.rstrip("/") + "/chat"
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        # strict=False tolerates a raw control char the 8B occasionally emits
        # inside answer_text (robustness gap noted in the node1 verification).
        return json.loads(r.read().decode("utf-8", "replace"), strict=False)


def _retrieve_http(question: str, *, endpoint: str, k: int, use_reranker: bool,
                   use_tabicl: bool, use_llm: bool) -> dict:
    import urllib.request

    body = json.dumps({"query": question, "k": k, "use_reranker": use_reranker,
                       "use_tabicl": use_tabicl, "use_llm": use_llm}).encode()
    url = endpoint.rstrip("/") + "/retrieve"
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8", "replace"), strict=False)


def _chat_genlocal(question: str, *, endpoint: str, k: int, model: str, device: str,
                   use_reranker: bool, use_tabicl: bool, use_llm: bool) -> dict:
    """Retrieve via the live server's ``/retrieve`` (reuses its loaded index — no
    double GPU load), then run ``generate_answer`` LOCALLY with the current
    ``rag/chat`` code (fixed schema + prompt + value-grounding). Lets us measure the
    fixed chatbot on node1 without restarting the live serving stack."""
    from rag.chat.generate import generate_answer
    from rag.chat.schemas import ChatReq

    retrieved = _retrieve_http(question, endpoint=endpoint, k=k,
                               use_reranker=use_reranker, use_tabicl=use_tabicl,
                               use_llm=use_llm)
    req = ChatReq(question=question, k=k, model=model, use_tabicl=use_tabicl,
                  use_reranker=use_reranker, use_llm=use_llm)
    return generate_answer(req, retrieved, model=model, device=device)


def _chat_agent(question: str, *, endpoint: Optional[str], k: int, model: str,
                device: str, use_reranker: bool, use_tabicl: bool, use_llm: bool,
                max_iters: int) -> dict:
    """Agentic/iterative backend (``rag.chat.agent.agentic_answer``): the LLM issues
    a sequence of queries (initial + refinements) and answers over the accumulated
    context. If ``endpoint`` is set, each query retrieves via the live server's
    ``/retrieve`` (reuses its loaded index — no double GPU load, mirrors --gen-local);
    otherwise retrieval runs in-process."""
    from rag.chat.agent import agentic_answer

    retrieve_fn = None
    if endpoint:
        def retrieve_fn(q: str, kk: int) -> dict:  # noqa: ANN001
            return _retrieve_http(q, endpoint=endpoint, k=kk,
                                  use_reranker=use_reranker, use_tabicl=use_tabicl,
                                  use_llm=use_llm)
    return agentic_answer(
        question, model=model, k=k, max_iters=max_iters, device=device,
        use_tabicl=use_tabicl, use_reranker=use_reranker, use_llm=use_llm,
        retrieve_fn=retrieve_fn)


def _apply_mitigation(resp: dict) -> dict:
    """Client-side equivalent of the S13 grounding mitigations, so the same live
    server response can be scored baseline-vs-mitigated without a server restart.

    Reuses the production functions in ``rag.chat.generate``: sanitize answer_text
    and restrict citations to rows whose text contains the emitted value
    (value-substring grounding, recall-safe).
    """
    from rag.chat.generate import grounded_source_ids, sanitize_text

    ans = resp.get("answer", {}) or {}
    if ans.get("answer_text"):
        ans["answer_text"] = sanitize_text(ans["answer_text"])
    new_ids = set(grounded_source_ids(ans, resp.get("context", {}) or {}))
    if ans.get("source_ids"):
        ans["source_ids"] = [s for s in ans["source_ids"] if s in new_ids]
    resp["citations"] = [c for c in (resp.get("citations") or [])
                         if c.get("context_id") in new_ids]
    return resp


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def _bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42,
                  alpha: float = 0.05) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return (lo, hi)


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def aggregate(results: list[RewardResult]) -> dict:
    combined = [r.combined_reward for r in results]
    answer = [r.answer_score for r in results]
    src_f1 = [r.source_f1 for r in results]
    grounded = [1.0 if r.grounded_correct else 0.0 for r in results]

    ci_lo, ci_hi = _bootstrap_ci(combined)
    out: dict = {
        "n": len(results),
        "weights": {"answer": W_ANSWER, "source_f1": W_SOURCE},
        "mean_combined_reward": _mean(combined),
        "combined_reward_ci95": [ci_lo, ci_hi],
        "mean_answer_score": _mean(answer),
        "mean_source_precision": _mean([r.source_precision for r in results]),
        "mean_source_recall": _mean([r.source_recall for r in results]),
        "mean_source_f1": _mean(src_f1),
        "grounded_correct_rate": _mean(grounded),
        "answer_correct_rate": _mean([1.0 if r.answer_correct else 0.0 for r in results]),
        "insufficient_context_rate": _mean(
            [1.0 if r.insufficient_context else 0.0 for r in results]),
    }

    def _breakdown(keyfn) -> dict:
        groups: dict[str, list[RewardResult]] = defaultdict(list)
        for r in results:
            groups[keyfn(r)].append(r)
        d = {}
        for key, rs in sorted(groups.items()):
            d[key] = {
                "n": len(rs),
                "mean_answer_score": _mean([r.answer_score for r in rs]),
                "answer_correct_rate": _mean([1.0 if r.answer_correct else 0.0 for r in rs]),
                "mean_source_f1": _mean([r.source_f1 for r in rs]),
                "mean_combined_reward": _mean([r.combined_reward for r in rs]),
                "grounded_correct_rate": _mean([1.0 if r.grounded_correct else 0.0 for r in rs]),
            }
        return d

    out["by_answer_type"] = _breakdown(lambda r: r.answer_type)
    out["by_family"] = _breakdown(lambda r: r.family)
    out["by_difficulty"] = _breakdown(lambda r: r.difficulty)

    # S17 tiered phrasing-robustness: per-tier means + the unanswerable tier's
    # refusal_accuracy (fraction of refusal-gold items the model correctly refused).
    if any(r.phrasing_tier for r in results):
        groups: dict[str, list[RewardResult]] = defaultdict(list)
        for r in results:
            groups[r.phrasing_tier or "unspecified"].append(r)
        tier_out: dict = {}
        for key, rs in sorted(groups.items()):
            entry = {
                "n": len(rs),
                "mean_combined_reward": _mean([r.combined_reward for r in rs]),
                "mean_answer_score": _mean([r.answer_score for r in rs]),
                "answer_correct_rate": _mean([1.0 if r.answer_correct else 0.0 for r in rs]),
                "mean_source_f1": _mean([r.source_f1 for r in rs]),
                "grounded_correct_rate": _mean([1.0 if r.grounded_correct else 0.0 for r in rs]),
                "insufficient_context_rate": _mean(
                    [1.0 if r.insufficient_context else 0.0 for r in rs]),
            }
            refusal_items = [r for r in rs if r.is_refusal]
            if refusal_items:
                # a refusal is correct iff the model declared insufficient_context
                entry["n_refusal_gold"] = len(refusal_items)
                entry["refusal_accuracy"] = _mean(
                    [1.0 if r.answer_correct else 0.0 for r in refusal_items])
            tier_out[key] = entry
        out["by_phrasing_tier"] = tier_out
    return out


def flatten_for_mlflow(summary: dict) -> dict[str, float]:
    flat: dict[str, float] = {}
    for k in ("mean_combined_reward", "mean_answer_score", "mean_source_precision",
              "mean_source_recall", "mean_source_f1", "grounded_correct_rate",
              "answer_correct_rate", "insufficient_context_rate"):
        flat[k] = float(summary[k])
    flat["combined_reward_ci95_lo"] = float(summary["combined_reward_ci95"][0])
    flat["combined_reward_ci95_hi"] = float(summary["combined_reward_ci95"][1])
    for dim in ("by_answer_type", "by_family", "by_difficulty"):
        for key, d in summary[dim].items():
            flat[f"{dim}.{key}.answer_score"] = float(d["mean_answer_score"])
            flat[f"{dim}.{key}.source_f1"] = float(d["mean_source_f1"])
            flat[f"{dim}.{key}.combined"] = float(d["mean_combined_reward"])
    for key, d in summary.get("by_phrasing_tier", {}).items():
        flat[f"by_phrasing_tier.{key}.combined"] = float(d["mean_combined_reward"])
        flat[f"by_phrasing_tier.{key}.answer_score"] = float(d["mean_answer_score"])
        flat[f"by_phrasing_tier.{key}.source_f1"] = float(d["mean_source_f1"])
        flat[f"by_phrasing_tier.{key}.grounded"] = float(d["grounded_correct_rate"])
        flat[f"by_phrasing_tier.{key}.insufficient_ctx_rate"] = float(
            d["insufficient_context_rate"])
        if "refusal_accuracy" in d:
            flat[f"by_phrasing_tier.{key}.refusal_accuracy"] = float(d["refusal_accuracy"])
    return flat


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run(items: list[QAItem], *, backend, limit: Optional[int],
        verbose: bool) -> tuple[list[RewardResult], list[dict]]:
    results: list[RewardResult] = []
    predictions: list[dict] = []
    todo = items[:limit] if limit else items
    if verbose:
        print(f"{'id':28s} {'type':6s} {'ans':>4s} {'srcF1':>6s} {'comb':>5s}  grounded")
    for i, item in enumerate(todo):
        t0 = time.time()
        try:
            resp = backend(item.question)
        except Exception as e:                      # backend failure -> empty answer
            print(f"[score] chat failed for {item.id}: {type(e).__name__}: {e}")
            resp = {"answer": {"answer_type": "text", "insufficient_context": True},
                    "citations": []}
        res = score_item(item, resp)
        results.append(res)
        ans = resp.get("answer", {})
        predictions.append({
            "id": item.id, "question": item.question, "answer_type": item.answer_type,
            "family": item.family, "difficulty": item.difficulty,
            "phrasing_tier": item.phrasing_tier, "base_id": item.base_id,
            "gold_answer": item.gold_answer, "gold_source_uids": item.gold_source_uids,
            "predicted_answer": ans, "cited_uids": res.detail.get("cited_uids", []),
            "reward": res.to_dict(), "latency_s": round(time.time() - t0, 3),
            # agentic backend only: the sequence of queries issued + #rounds.
            "query_trace": resp.get("query_trace"), "n_rounds": resp.get("n_rounds"),
        })
        if verbose:
            print(f"{item.id:28s} {item.answer_type:6s} {res.answer_score:4.2f} "
                  f"{res.source_f1:6.2f} {res.combined_reward:5.2f}  "
                  f"{'Y' if res.grounded_correct else '.'}")
    return results, predictions


def write_results(summary: dict, predictions: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / "predictions.jsonl", "w") as fh:
        for p in predictions:
            fh.write(json.dumps(p, ensure_ascii=False, default=str) + "\n")


def _print_summary(summary: dict) -> None:
    print("\n" + "=" * 70)
    print(f"QA-EVAL  n={summary['n']}  model-agnostic aggregate")
    lo, hi = summary["combined_reward_ci95"]
    print(f"  mean combined reward : {summary['mean_combined_reward']:.3f}  "
          f"(95% CI [{lo:.3f}, {hi:.3f}])")
    print(f"  mean answer score    : {summary['mean_answer_score']:.3f}")
    print(f"  mean source F1       : {summary['mean_source_f1']:.3f}  "
          f"(P={summary['mean_source_precision']:.3f} R={summary['mean_source_recall']:.3f})")
    print(f"  grounded-correct rate: {summary['grounded_correct_rate']:.3f}")
    print(f"  insufficient-ctx rate: {summary['insufficient_context_rate']:.3f}")
    for dim in ("by_answer_type", "by_family", "by_difficulty"):
        print(f"\n  {dim}:")
        print(f"    {'key':14s} {'n':>3s} {'ans':>5s} {'acc':>5s} {'srcF1':>6s} {'comb':>5s} {'grnd':>5s}")
        for key, d in summary[dim].items():
            print(f"    {key:14s} {d['n']:3d} {d['mean_answer_score']:5.2f} "
                  f"{d['answer_correct_rate']:5.2f} {d['mean_source_f1']:6.2f} "
                  f"{d['mean_combined_reward']:5.2f} {d['grounded_correct_rate']:5.2f}")
    if summary.get("by_phrasing_tier"):
        print("\n  by_phrasing_tier:")
        print(f"    {'tier':14s} {'n':>3s} {'ans':>5s} {'srcF1':>6s} {'comb':>5s} "
              f"{'grnd':>5s} {'ins%':>5s} {'refus':>6s}")
        for key, d in summary["by_phrasing_tier"].items():
            ref = f"{d['refusal_accuracy']:6.2f}" if "refusal_accuracy" in d else "     -"
            print(f"    {key:14s} {d['n']:3d} {d['mean_answer_score']:5.2f} "
                  f"{d['mean_source_f1']:6.2f} {d['mean_combined_reward']:5.2f} "
                  f"{d['grounded_correct_rate']:5.2f} {d['insufficient_context_rate']:5.2f} "
                  f"{ref}")
    print("=" * 70)


# --------------------------------------------------------------------------- #
# MLflow
# --------------------------------------------------------------------------- #
def _existing_run_names(uri: str) -> set[str]:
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
    except Exception as e:
        print(f"[qa-mlflow] could not list existing runs ({e}); proceeding.")
        return set()


def log_mlflow(summary: dict, predictions_path: Path, *, model: str, device: str,
               k: int, dataset_path: str, corpus_hash: str, use_reranker: bool,
               use_tabicl: bool, run_suffix: str = "", mitigate: bool = False,
               run_name: str = "") -> Optional[str]:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        print("[qa-mlflow] MLFLOW_TRACKING_URI unset — skipping (run `make mlflow`).")
        return None
    from mlops.tracking import track_run

    corpus_tag = corpus_hash[:8]
    if run_name:                                   # explicit override (--run-name)
        run_name = run_name
    else:
        run_name = f"qa-eval--{model.replace(':', '_')}--{corpus_tag}"
        if run_suffix:
            run_name += f"--{run_suffix}"
    if run_name in _existing_run_names(uri):
        print(f"[qa-mlflow] run {run_name!r} already exists — skipping (idempotent).")
        return run_name
    backend = summary.get("config", {}).get("backend", "")
    tier_dist = {k: v["n"] for k, v in summary.get("by_phrasing_tier", {}).items()}
    tier_dist_str = ",".join(f"{k}:{v}" for k, v in sorted(tier_dist.items()))
    params = {
        "chat_model": model, "device": device, "k_retrieve": k,
        "use_reranker": use_reranker, "use_tabicl": use_tabicl,
        "n_items": summary["n"], "dataset": os.path.basename(dataset_path),
        "corpus_hash": corpus_hash, "reward_weights": f"{W_ANSWER}/{W_SOURCE}",
        "mitigation": "value_grounding+sanitize" if mitigate else "none",
        "backend": backend, "phrasing_tiers": tier_dist_str or "none",
    }
    tags = {"study": "S13_qa_reward", "phase": "eval", "host": os.uname().nodename,
            "corpus": corpus_tag, "gold": "programmatic (eval/qa/execute.py)",
            "contract": "rag/chat ChatResponse (S12)",
            "backend": backend, "phrasing_tier": tier_dist_str or "none",
            "variant": run_suffix or ("mitigated" if mitigate else "baseline")}
    with track_run(run_name, params=params, experiment=EXPERIMENT, tags=tags,
                   tracking_uri=uri) as run:
        run.log_metrics(flatten_for_mlflow(summary))
        run.log_artifact(str(predictions_path), artifact_path="qa")
    print(f"[qa-mlflow] logged run {run_name!r} to experiment {EXPERIMENT!r}")
    return run_name


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Score the chatbot on the QA dataset.")
    ap.add_argument("--dataset", "--data", dest="dataset",
                    default="eval/qa/dataset.jsonl",
                    help="QA dataset jsonl (e.g. eval/qa/dataset_tiered.jsonl)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--in-process", action="store_true", default=True)
    ap.add_argument("--endpoint", default=None, help="HTTP /chat base URL (overrides in-process)")
    ap.add_argument("--gen-local", action="store_true",
                    help="retrieve via --endpoint /retrieve but GENERATE locally with the "
                         "current rag/chat code (measure the fixed chatbot without a restart)")
    ap.add_argument("--backend", choices=["auto", "http", "genlocal", "agent"],
                    default="auto",
                    help="auto (default: genlocal if --endpoint+--gen-local, http if "
                         "--endpoint, else in-process single-pass) | agent (iterative "
                         "rag.chat.agent; with --endpoint each query retrieves via /retrieve)")
    ap.add_argument("--max-iters", "--agent-max-iters", dest="max_iters",
                    type=int, default=3,
                    help="agent backend: max retrieve+refine rounds (default 3)")
    ap.add_argument("--run-name", default="",
                    help="explicit MLflow run name (overrides the auto qa-eval--… name)")
    ap.add_argument("--no-reranker", action="store_true")
    ap.add_argument("--use-tabicl", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="retrieval w/o LLM query parse")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    ap.add_argument("--mlflow", action="store_true", help="log to the tabcl-qa-eval experiment")
    ap.add_argument("--mitigate", action="store_true",
                    help="apply value-grounding citation filter + answer_text sanitize "
                         "to each response before scoring (S13 over-citation mitigation)")
    ap.add_argument("--run-suffix", default="",
                    help="suffix for the MLflow run name + out-dir (e.g. baseline/mitigated)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    items = load_dataset(args.dataset)
    corpus_hash = items[0].corpus_hash if items else ""
    use_reranker = not args.no_reranker
    use_llm = not args.no_llm
    print(f"loaded {len(items)} items from {args.dataset}  (corpus_hash={corpus_hash})")

    if args.backend == "agent":
        _raw_backend = lambda q: _chat_agent(  # noqa: E731
            q, endpoint=args.endpoint, k=args.k, model=args.model, device=args.device,
            use_reranker=use_reranker, use_tabicl=args.use_tabicl, use_llm=use_llm,
            max_iters=args.max_iters)
        src = f"retrieve@{args.endpoint}" if args.endpoint else "in-process"
        print(f"backend: AGENT (iterative, max_iters={args.max_iters}, {src}, "
              f"model={args.model})")
    elif args.endpoint and args.gen_local:
        _raw_backend = lambda q: _chat_genlocal(  # noqa: E731
            q, endpoint=args.endpoint, k=args.k, model=args.model, device=args.device,
            use_reranker=use_reranker, use_tabicl=args.use_tabicl, use_llm=use_llm)
        print(f"backend: retrieve@{args.endpoint} + generate LOCAL (fixed rag/chat)")
    elif args.endpoint:
        _raw_backend = lambda q: _chat_http(  # noqa: E731
            q, endpoint=args.endpoint, k=args.k, model=args.model,
            use_reranker=use_reranker, use_tabicl=args.use_tabicl, use_llm=use_llm)
        print(f"backend: HTTP {args.endpoint}")
    else:
        _raw_backend = lambda q: _chat_inprocess(  # noqa: E731
            q, k=args.k, model=args.model, device=args.device,
            use_reranker=use_reranker, use_tabicl=args.use_tabicl, use_llm=use_llm)
        print(f"backend: in-process (model={args.model}, device={args.device})")

    if args.mitigate:
        backend = lambda q, _b=_raw_backend: _apply_mitigation(_b(q))  # noqa: E731
        print("mitigation: value-grounding citation filter + answer_text sanitize")
    else:
        backend = _raw_backend

    results, predictions = run(items, backend=backend, limit=args.limit,
                               verbose=not args.quiet)
    summary = aggregate(results)
    _backend_label = (f"agent(max_iters={args.max_iters})" if args.backend == "agent"
                      else "genlocal" if (args.endpoint and args.gen_local)
                      else "http" if args.endpoint else "in-process")
    summary["config"] = {
        "model": args.model, "device": args.device, "k": args.k,
        "use_reranker": use_reranker, "use_tabicl": args.use_tabicl,
        "dataset": args.dataset, "corpus_hash": corpus_hash,
        "backend": _backend_label,
    }
    summary["config"]["mitigation"] = "value_grounding+sanitize" if args.mitigate else "none"
    out_dir = Path(args.out_dir)
    if args.run_suffix:
        out_dir = out_dir / args.run_suffix
    write_results(summary, predictions, out_dir)
    _print_summary(summary)
    print(f"\nwrote {out_dir/'summary.json'} and {out_dir/'predictions.jsonl'}")

    if args.mlflow:
        log_mlflow(summary, out_dir / "predictions.jsonl", model=args.model,
                   device=args.device, k=args.k, dataset_path=args.dataset,
                   corpus_hash=corpus_hash, use_reranker=use_reranker,
                   use_tabicl=args.use_tabicl, run_suffix=args.run_suffix,
                   mitigate=args.mitigate, run_name=args.run_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
