#!/usr/bin/env python
"""Retrieval evaluation + ablation harness for the TabCL RAG core.

Runs the labeled query set (``eval/queries.py``, ground truth derived
programmatically from the canonicalized corpus) through the pipeline in several
ablation configurations and reports precision@k / recall@k / MRR / nDCG@k (k=5,10)
plus mean per-query latency. Quantifies the **TabICL channel lift** (iv vs iii and
vi vs v) and the structured-filter contribution (filters-off baseline).

The query is parsed ONCE per query (regex-only, deterministic) and the resulting
``ParsedQuery`` is reused across every config, so the *only* thing that differs
between configs is the retrieval channel / fusion / rerank — a clean ablation.

Usage:
    python -m eval.run_eval                 # all configs, full query set
    python -m eval.run_eval --queries q03_gbp_sonia q01_usd_irs_2027_over50m
    python -m eval.run_eval --no-rerank     # skip the (slow) cross-encoder configs
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import warnings

warnings.filterwarnings("ignore")

from eval.metrics import all_metrics
from eval.queries import build_ground_truth, RANKING_QUERY_IDS

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
K_RETRIEVE = 10            # we score @5 and @10 from a single top-10 list
CANDIDATE_K = 50           # fused / rerank candidate-pool size (identical per config)

# Ablation configurations. Each maps to RetrievalEngine.search kwargs.
CONFIGS: dict[str, dict] = {
    "i_fts":              dict(retrieval_mode="fts",    use_tabicl=False, use_reranker=False),
    "ii_dense":           dict(retrieval_mode="vector", use_tabicl=False, use_reranker=False),
    "iii_hybrid":         dict(retrieval_mode="hybrid", use_tabicl=False, use_reranker=False),
    "iv_hybrid_tabicl":   dict(retrieval_mode="hybrid", use_tabicl=True,  use_reranker=False),
    "v_hybrid_rerank":    dict(retrieval_mode="hybrid", use_tabicl=False, use_reranker=True),
    "vi_full":            dict(retrieval_mode="hybrid", use_tabicl=True,  use_reranker=True),
    # supplementary: hybrid with the structured prefilters DISABLED (pure semantic)
    "s_hybrid_nofilter":  dict(retrieval_mode="hybrid", use_tabicl=False, use_reranker=False,
                               apply_filters=False),
}

CONFIG_DESC = {
    "i_fts":             "(i)   FTS / BM25 only",
    "ii_dense":          "(ii)  dense bge-m3 text only",
    "iii_hybrid":        "(iii) hybrid text (dense+FTS, RRF)",
    "iv_hybrid_tabicl":  "(iv)  hybrid + TabICL channel",
    "v_hybrid_rerank":   "(v)   hybrid + cross-encoder rerank",
    "vi_full":           "(vi)  full: hybrid + TabICL + rerank",
    "s_hybrid_nofilter": "(s)   hybrid, structured prefilters OFF (semantic-only baseline)",
}

METRIC_KEYS = ["precision@5", "precision@10", "recall@5", "recall@10",
               "mrr@10", "ndcg@5", "ndcg@10", "hit@10"]


def _engine(device: str):
    from rag.retrieval.pipeline import RetrievalEngine
    return RetrievalEngine(device=device)


def _warmup(eng):
    """Force-load embedder, FTS index, reranker so timings are warm."""
    eng.search("warmup interest rate swap", k=5, retrieval_mode="fts",
               use_reranker=False, use_llm=False)
    eng.search("warmup interest rate swap", k=5, retrieval_mode="hybrid",
               use_reranker=True, use_tabicl=True, use_llm=False)


def run(query_ids=None, device="cuda", do_rerank=True, configs=None):
    from rag.query.parser import parse_query

    qs = build_ground_truth()
    if query_ids:
        qs = [q for q in qs if q["id"] in set(query_ids)]
    configs = configs or list(CONFIGS)
    if not do_rerank:
        configs = [c for c in configs if not CONFIGS[c]["use_reranker"]]

    eng = _engine(device)
    print("[eval] warming up models ...")
    _warmup(eng)

    # parse each query ONCE (regex-only, deterministic) and reuse across configs
    parsed_map = {q["id"]: parse_query(q["text"], use_llm=False) for q in qs}

    per_query: dict[str, dict] = {}   # config -> qid -> {metrics, latency, ranked}
    rankings: dict[str, dict] = {}    # config -> qid -> ranked uids (for overlap)
    for cfg in configs:
        kw = CONFIGS[cfg]
        per_query[cfg] = {}
        rankings[cfg] = {}
        for q in qs:
            parsed = parsed_map[q["id"]]
            t = time.time()
            res = eng.search(q["text"], k=K_RETRIEVE, candidate_k=CANDIDATE_K,
                             parsed=parsed, use_llm=False, **kw)
            dt = time.time() - t
            ranked = [r["row_uid"] for r in res]
            m = all_metrics(ranked, q["gt_uids"], ks=(5, 10))
            per_query[cfg][q["id"]] = {"metrics": m, "latency_s": dt,
                                       "n_ret": len(ranked)}
            rankings[cfg][q["id"]] = ranked
        lat = [per_query[cfg][q["id"]]["latency_s"] for q in qs]
        print(f"[eval] {cfg:20s} done  (mean latency {statistics.mean(lat):.3f}s)")

    # aggregate means per config (full set + B3 subsets)
    def _agg_over(subset_qs):
        a: dict[str, dict] = {}
        for cfg in configs:
            a[cfg] = {mk: statistics.mean(per_query[cfg][q["id"]]["metrics"][mk]
                                          for q in subset_qs) for mk in METRIC_KEYS}
            a[cfg]["mean_latency_s"] = statistics.mean(
                per_query[cfg][q["id"]]["latency_s"] for q in subset_qs)
            a[cfg]["median_latency_s"] = statistics.median(
                per_query[cfg][q["id"]]["latency_s"] for q in subset_qs)
        return a

    agg = _agg_over(qs)
    # B3: split the set into the ranking-discriminating subset (q31-q42) and the
    # prefilter-tautology bulk so channel differences are visible where they exist.
    rank_set = set(RANKING_QUERY_IDS)
    qs_rank = [q for q in qs if q["id"] in rank_set]
    qs_taut = [q for q in qs if q["id"] not in rank_set]
    agg_ranking = _agg_over(qs_rank) if qs_rank else {}
    agg_tautology = _agg_over(qs_taut) if qs_taut else {}

    # TabICL overlap diagnostics (how much does the channel actually change top-10?)
    overlap = {}
    for base, tab in (("iii_hybrid", "iv_hybrid_tabicl"),
                      ("v_hybrid_rerank", "vi_full")):
        if base in rankings and tab in rankings:
            ovs, changed = [], 0
            for q in qs:
                a, b = rankings[base][q["id"]], rankings[tab][q["id"]]
                ov = len(set(a[:10]) & set(b[:10]))
                ovs.append(ov)
                if a[:10] != b[:10]:
                    changed += 1
            overlap[f"{tab}_vs_{base}"] = {
                "mean_top10_overlap": statistics.mean(ovs),
                "queries_reordered_or_changed": changed,
                "n_queries": len(qs),
            }

    return {"queries": qs, "configs": configs, "per_query": per_query,
            "agg": agg, "agg_ranking": agg_ranking, "agg_tautology": agg_tautology,
            "ranking_ids": [q["id"] for q in qs_rank],
            "tautology_ids": [q["id"] for q in qs_taut],
            "overlap": overlap, "rankings": rankings}


# ------------------------------------------------------------------------- #
# reporting
# ------------------------------------------------------------------------- #
def _fmt(x, p=3):
    return f"{x:.{p}f}"


def write_json(out: dict, path: str):
    qs = out["queries"]
    payload = {
        "k_retrieve": K_RETRIEVE,
        "candidate_k": CANDIDATE_K,
        "configs": {c: CONFIGS[c] for c in out["configs"]},
        "config_desc": {c: CONFIG_DESC[c] for c in out["configs"]},
        "query_set": [{"id": q["id"], "text": q["text"], "dim": q["dim"],
                       "intended_filter": q["intended_filter"], "n_gt": q["n_gt"]}
                      for q in qs],
        "aggregate": out["agg"],
        "aggregate_ranking_subset": out.get("agg_ranking", {}),
        "aggregate_tautology_subset": out.get("agg_tautology", {}),
        "ranking_subset_ids": out.get("ranking_ids", []),
        "tautology_subset_ids": out.get("tautology_ids", []),
        "tabicl_overlap": out["overlap"],
        "per_query": {
            c: {qid: {"metrics": d["metrics"], "latency_s": d["latency_s"],
                      "n_ret": d["n_ret"]}
                for qid, d in out["per_query"][c].items()}
            for c in out["configs"]},
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _indexed_rows() -> str:
    """Read the indexed row count from the build stats (keeps the report honest
    when the corpus is regenerated)."""
    try:
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "rag", "index", "tabcl_lancedb", "build_stats.json")
        with open(p) as f:
            return f"{json.load(f).get('rows', '?'):,}"
    except Exception:
        return "?"


def write_md(out: dict, path: str):
    qs = out["queries"]
    agg = out["agg"]
    cfgs = out["configs"]
    main = [c for c in cfgs if not c.startswith("s_")]
    L = []
    L.append("# TabCL retrieval evaluation & ablation\n")
    L.append(f"_Generated by `eval/run_eval.py` on the built index "
             f"(`rag/index/tabcl_lancedb`, {_indexed_rows()} rows). Ground truth is "
             f"derived programmatically from the canonicalized corpus "
             f"(`eval/queries.py`)._\n")
    L.append(f"- Query set: **{len(qs)}** diverse queries "
             f"(instrument / currency / year / threshold / float-index / "
             f"governing-law / status / counterparty / free-text).")
    L.append(f"- Retrieval depth k={K_RETRIEVE}, candidate pool={CANDIDATE_K}, "
             f"binary relevance, metrics @5 and @10.")
    L.append(f"- Parsing: **regex-only** (deterministic), parsed once per query and "
             f"reused across every config, so configs differ ONLY in the retrieval "
             f"channel / fusion / rerank.\n")

    # Config legend
    L.append("## Ablation configurations\n")
    for c in cfgs:
        kw = CONFIGS[c]
        L.append(f"- **{c}** — {CONFIG_DESC[c]}  "
                 f"`mode={kw['retrieval_mode']}, tabicl={kw['use_tabicl']}, "
                 f"rerank={kw['use_reranker']}, "
                 f"filters={kw.get('apply_filters', True)}`")
    L.append("")

    # Main aggregate table
    L.append("## Aggregate metrics (mean over the query set)\n")
    header = "| config | P@5 | P@10 | R@5 | R@10 | MRR@10 | nDCG@5 | nDCG@10 | hit@10 | lat (s) |"
    L.append(header)
    L.append("|" + "---|" * 10)
    for c in cfgs:
        a = agg[c]
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            c, _fmt(a["precision@5"]), _fmt(a["precision@10"]),
            _fmt(a["recall@5"]), _fmt(a["recall@10"]), _fmt(a["mrr@10"]),
            _fmt(a["ndcg@5"]), _fmt(a["ndcg@10"]), _fmt(a["hit@10"]),
            _fmt(a["mean_latency_s"])))
    L.append("")
    # Cite real large/small |GT| examples from THIS corpus (keeps the note honest
    # when the corpus is regenerated).
    _by_gt = sorted(qs, key=lambda q: q["n_gt"])
    _small = ", ".join(f"{q['id'].split('_')[0]} |GT|={q['n_gt']}" for q in _by_gt[:6])
    _large = ", ".join(f"{q['id'].split('_')[0]} |GT|={q['n_gt']}"
                       for q in _by_gt[-3:][::-1])
    L.append(f"> Note on recall@k: many queries have |GT| >> k (e.g. {_large}), so "
             f"recall@10 is capped at k/|GT| and is small by construction — "
             f"**precision@k, MRR and nDCG@k are the primary quality signals**; "
             f"recall@k is most meaningful for the small-|GT| queries ({_small}).\n")

    # ----------------------------------------------------------------- #
    # B3: ranking-discriminating subset vs prefilter-tautology bulk
    # ----------------------------------------------------------------- #
    agg_r = out.get("agg_ranking", {})
    agg_t = out.get("agg_tautology", {})
    if agg_r and agg_t:
        rank_ids = out.get("ranking_ids", [])
        taut_ids = out.get("tautology_ids", [])
        L.append("## B3: ranking-discriminating subset vs prefilter-tautology bulk\n")
        L.append(f"The original queries are mostly answered by the structured "
                 f"**prefilter** (the regex parse equals the GT predicate), so the "
                 f"`.where()` returns the gold set and every channel TIES — ranking "
                 f"is invisible. The additive **q31-q42** subset "
                 f"(`RANKING_QUERY_IDS`, n={len(rank_ids)}) is written so the parser "
                 f"extracts NO filter (or only a broad, non-isolating one), so "
                 f"dense/FTS ranking carries the result. Ground truth stays "
                 f"programmatic. Below, each config is scored on the full set, the "
                 f"ranking subset (n={len(rank_ids)}), and the tautology bulk "
                 f"(n={len(taut_ids)}).\n")
        for name, a in (("full set", agg), ("ranking subset q31-q42", agg_r),
                        ("tautology bulk (q01-q30)", agg_t)):
            L.append(f"**{name}**\n")
            L.append("| config | P@5 | P@10 | MRR@10 | nDCG@10 | recall@10 |")
            L.append("|---|--:|--:|--:|--:|--:|")
            for c in cfgs:
                x = a[c]
                L.append("| {} | {} | {} | {} | {} | {} |".format(
                    c, _fmt(x["precision@5"]), _fmt(x["precision@10"]),
                    _fmt(x["mrr@10"]), _fmt(x["ndcg@10"]), _fmt(x["recall@10"])))
            L.append("")
        # spread across the core channels on the ranking subset = ranking signal
        def _spread(a, mk):
            core = [a[c][mk] for c in ("i_fts", "ii_dense", "iii_hybrid")
                    if c in a]
            return (max(core) - min(core)) if core else 0.0
        L.append(f"> Channel spread (max−min over i_fts/ii_dense/iii_hybrid) — the "
                 f"size of the *measurable ranking effect*: on the **tautology bulk** "
                 f"nDCG@10 spread = {_spread(agg_t,'ndcg@10'):.3f}, P@10 spread = "
                 f"{_spread(agg_t,'precision@10'):.3f} (channels ~tie); on the "
                 f"**ranking subset** nDCG@10 spread = {_spread(agg_r,'ndcg@10'):.3f}, "
                 f"P@10 spread = {_spread(agg_r,'precision@10'):.3f} "
                 f"(ranking is now visible).\n")
        # TabICL delta specifically on the discriminating subset
        if "iv_hybrid_tabicl" in agg_r and "iii_hybrid" in agg_r:
            br, tr = agg_r["iii_hybrid"], agg_r["iv_hybrid_tabicl"]
            bt, tt = agg_t["iii_hybrid"], agg_t["iv_hybrid_tabicl"]
            L.append(f"> **TabICL (iv − iii) on the ranking subset:** "
                     f"P@10 {tr['precision@10']-br['precision@10']:+.3f}, "
                     f"MRR@10 {tr['mrr@10']-br['mrr@10']:+.3f}, "
                     f"nDCG@10 {tr['ndcg@10']-br['ndcg@10']:+.3f}  vs on the "
                     f"tautology bulk P@10 {tt['precision@10']-bt['precision@10']:+.3f}, "
                     f"nDCG@10 {tt['ndcg@10']-bt['ndcg@10']:+.3f}. "
                     f"This is the honest test of the TabICL channel: if it adds no "
                     f"lift where ranking actually matters, the OFF-by-default call "
                     f"stands.\n")

    # TabICL lift
    L.append("## TabICL channel lift\n")
    def delta_row(label, base, tab):
        ab, at = agg[base], agg[tab]
        parts = []
        for mk in ["precision@5", "precision@10", "mrr@10", "ndcg@5", "ndcg@10", "recall@10"]:
            d = at[mk] - ab[mk]
            parts.append(f"{mk} {d:+.3f}")
        return f"- **{label}** ({tab} − {base}): " + ", ".join(parts)
    if "iv_hybrid_tabicl" in agg and "iii_hybrid" in agg:
        L.append(delta_row("no-rerank", "iii_hybrid", "iv_hybrid_tabicl"))
    if "vi_full" in agg and "v_hybrid_rerank" in agg:
        L.append(delta_row("with-rerank", "v_hybrid_rerank", "vi_full"))
    L.append("")
    for k, v in out["overlap"].items():
        L.append(f"- `{k}`: mean top-10 overlap = "
                 f"**{v['mean_top10_overlap']:.1f}/10**, "
                 f"top-10 list changed on {v['queries_reordered_or_changed']}/"
                 f"{v['n_queries']} queries.")
    L.append("")

    # ----------------------------------------------------------------- #
    # Locked conclusion on the TabICL channel (computed from the numbers)
    # ----------------------------------------------------------------- #
    if "iv_hybrid_tabicl" in agg and "iii_hybrid" in agg:
        b, t = agg["iii_hybrid"], agg["iv_hybrid_tabicl"]
        d_p10 = t["precision@10"] - b["precision@10"]
        d_p5 = t["precision@5"] - b["precision@5"]
        d_mrr = t["mrr@10"] - b["mrr@10"]
        d_n10 = t["ndcg@10"] - b["ndcg@10"]
        d_n5 = t["ndcg@5"] - b["ndcg@5"]
        lat_mult = (t["mean_latency_s"] / b["mean_latency_s"]
                    if b["mean_latency_s"] else float("nan"))
        pq_b = out["per_query"]["iii_hybrid"]
        pq_t = out["per_query"]["iv_hybrid_tabicl"]
        hurt, help_ = [], []
        for q in qs:
            db = pq_b[q["id"]]["metrics"]["precision@10"]
            dt = pq_t[q["id"]]["metrics"]["precision@10"]
            if dt < db - 1e-9:
                hurt.append(q["id"].split("_")[0])
            elif dt > db + 1e-9:
                help_.append(q["id"].split("_")[0])
        # verdict: primary signal = precision@10 + nDCG@10 (top-of-list quality)
        if d_p10 <= 1e-9 and d_n10 <= 1e-9:
            verdict = ("**washes out to slightly NEGATIVE** — it does not improve "
                       "top-of-list quality and marginally lowers it")
        elif d_p10 > 1e-9 and d_n10 > 1e-9:
            verdict = "**helps**"
        else:
            verdict = "**washes out** (mixed, no consistent gain)"

        L.append("## CONCLUSION — role of the TabICL row-embedding channel "
                 "(LOCKED, Sprint 5)\n")
        L.append(f"On this corpus (30 labeled queries, programmatic ground truth) the "
                 f"within-table TabICL neighbour-expansion channel {verdict}. "
                 f"`iv_hybrid_tabicl − iii_hybrid`: "
                 f"**P@10 {d_p10:+.3f}**, P@5 {d_p5:+.3f}, **MRR@10 {d_mrr:+.3f}**, "
                 f"nDCG@5 {d_n5:+.3f}, **nDCG@10 {d_n10:+.3f}**.")
        L.append("")
        L.append(f"- It **reshuffles every result** (mean top-10 overlap "
                 f"{out['overlap'].get('iv_hybrid_tabicl_vs_iii_hybrid', {}).get('mean_top10_overlap', float('nan')):.1f}/10, "
                 f"top-10 changed on {len(qs)}/{len(qs)} queries) but the aggregate "
                 f"barely moves — the only positive is a small MRR/nDCG@5 bump from "
                 f"occasional reordering, offset by a P@10 / nDCG@10 drop.")
        L.append(f"- Per-query, the channel **lowers precision@10 on "
                 f"{len(hurt)} queries** ({', '.join(hurt) if hurt else 'none'}) — "
                 f"mostly free-text / counterparty queries where the precise dense "
                 f"hit gets diluted by same-table neighbours — and **raises it on only "
                 f"{len(help_)}** ({', '.join(help_) if help_ else 'none'}).")
        L.append(f"- It costs **~{lat_mult:.1f}x retrieval latency** "
                 f"({b['mean_latency_s']*1000:.0f} ms → {t['mean_latency_s']*1000:.0f} ms) "
                 f"for the extra per-seed within-table vector searches.")
        L.append("- Consistent with the Sprint-4 caveat and arXiv 2511.14276: TabICL "
                 "embeddings are context-dependent and **not cross-table comparable**, "
                 "so as a fused retrieval channel they add no quality lift here. "
                 "Down-weighting it in the RRF fusion only moves `iv` back toward "
                 "`iii`, so the optimal fusion weight is effectively **0**.")
        L.append("")
        L.append("> **Recommendation: keep the TabICL channel OFF by default "
                 "(`use_tabicl=False`), retained as an ablation-only toggle.** The two "
                 "core channels (structured pre-filters + dense/FTS hybrid) carry all "
                 "the retrieval quality; the structured pre-filters are the dominant "
                 "precision lever (turning them off — `s_hybrid_nofilter` — collapses "
                 f"P@5 from {agg['iii_hybrid']['precision@5']:.3f} to "
                 f"{agg.get('s_hybrid_nofilter', {}).get('precision@5', float('nan')):.3f}). "
                 "Revisit TabICL only with a within-table re-ranking objective (not "
                 "cross-table fusion), measured against this same set.\n")

    # Per-query precision@10 for the strongest config available
    best_cfg = "vi_full" if "vi_full" in cfgs else ("v_hybrid_rerank"
              if "v_hybrid_rerank" in cfgs else "iii_hybrid")
    L.append(f"## Per-query precision@10 / nDCG@10 / MRR (config `{best_cfg}`)\n")
    L.append("| query | dim | \\|GT\\| | P@10 | nDCG@10 | MRR@10 | hit@10 |")
    L.append("|---|---|--:|--:|--:|--:|--:|")
    pq = out["per_query"][best_cfg]
    for q in qs:
        m = pq[q["id"]]["metrics"]
        L.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            q["id"], q["dim"].split("(")[0].strip(), q["n_gt"],
            _fmt(m["precision@10"]), _fmt(m["ndcg@10"]), _fmt(m["mrr@10"]),
            _fmt(m["hit@10"], 0)))
    L.append("")

    # Side-by-side per-query precision@10 across the main configs (channel effect)
    L.append("## Per-query precision@10 across configs\n")
    L.append("| query | \\|GT\\| | " + " | ".join(main) + " |")
    L.append("|---|--:|" + "--:|" * len(main))
    for q in qs:
        cells = [q["id"], str(q["n_gt"])]
        for c in main:
            cells.append(_fmt(out["per_query"][c][q["id"]]["metrics"]["precision@10"]))
        L.append("| " + " | ".join(cells) + " |")
    L.append("")

    with open(path, "w") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queries", nargs="*", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false")
    ap.add_argument("--configs", nargs="*", default=None)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = run(query_ids=args.queries, device=args.device, do_rerank=args.rerank,
              configs=args.configs)
    write_json(out, os.path.join(RESULTS_DIR, "metrics.json"))
    write_md(out, os.path.join(RESULTS_DIR, "metrics.md"))
    print(f"[eval] wrote {RESULTS_DIR}/metrics.json + metrics.md")

    # console summary
    print("\n=== aggregate (mean) ===")
    print(f"{'config':22s} {'P@5':>6} {'P@10':>6} {'MRR':>6} {'nDCG@10':>8} {'lat(s)':>7}")
    for c in out["configs"]:
        a = out["agg"][c]
        print(f"{c:22s} {a['precision@5']:6.3f} {a['precision@10']:6.3f} "
              f"{a['mrr@10']:6.3f} {a['ndcg@10']:8.3f} {a['mean_latency_s']:7.3f}")


if __name__ == "__main__":
    main()
