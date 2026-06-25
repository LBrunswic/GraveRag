#!/usr/bin/env python
"""S10.3 statistical backbone for S5/S8/S9 — recompute CIs + paired significance
from EXISTING per-run artifacts. Offline, no GPU, no re-eval.

Outputs:
  tabicl_repro/results/significance_stats.json   (all numbers)
  tabicl_repro/results/cd_diagram_size_scaling.png (Demsar CD diagram, 4 trained sizes)
Prints a human summary.
"""
from __future__ import annotations
import json, itertools, math
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path as _P
REPO = str(_P(__file__).resolve().parents[1])
RES = f"{REPO}/tabicl_repro/results"
RNG = np.random.default_rng(0)
B = 10000  # bootstrap resamples

# Nemenyi critical values q_alpha (already /sqrt(2)) at alpha=0.05, indexed by k
NEMENYI_Q05 = {2:1.960,3:2.343,4:2.569,5:2.728,6:2.850,7:2.949,8:3.031,9:3.102,10:3.164}

def boot_mean_ci(vals, b=B, rng=RNG, alpha=0.05):
    vals = np.asarray(vals, float)
    n = len(vals)
    idx = rng.integers(0, n, size=(b, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100*alpha/2, 100*(1-alpha/2)])
    return float(vals.mean()), float(lo), float(hi)

def paired_boot_ci(diff, b=B, rng=RNG, alpha=0.05):
    """Bootstrap CI of the mean of paired differences."""
    diff = np.asarray(diff, float)
    n = len(diff)
    idx = rng.integers(0, n, size=(b, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100*alpha/2, 100*(1-alpha/2)])
    return float(diff.mean()), float(lo), float(hi)

def holm(pvals_named):
    """Holm-Bonferroni. pvals_named: list of (name, p). Returns dict name->(p, p_adj, reject@0.05)."""
    items = sorted(pvals_named, key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for i,(name,p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        adj = max(adj, prev)  # enforce monotonicity
        prev = adj
        out[name] = dict(p=float(p), p_holm=float(adj), reject=bool(adj < 0.05))
    return out

def wilcoxon_safe(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return float("nan"), 1.0
    try:
        w, p = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return float(w), float(p)
    except Exception:
        return float("nan"), float("nan")

def win_tie_loss(a, b, eps=1e-9):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    return int((d > eps).sum()), int((np.abs(d) <= eps).sum()), int((d < -eps).sum())

# ======================================================================= #
# Load artifacts
# ======================================================================= #
size = json.load(open(f"{RES}/size_scaling.json"))
spread = json.load(open(f"{RES}/spread_benchmark.json"))
s5 = json.load(open(f"{REPO}/eval/results/metrics.json"))

OUT = {"_meta": {"bootstrap_B": B, "rng_seed": 0, "alpha": 0.05,
                 "note": "Recomputed offline from existing per-run artifacts (no re-eval)."}}

# ======================================================================= #
# S9 — size scaling
# ======================================================================= #
# Trained sizes are read dynamically from the artifact (the `curve` entries with
# kind=="trained", already ordered by parameter count) so the released anchor is
# excluded and a re-run with a different size set (e.g. step-3000 -> p2019690) just works.
TRAINED = [c["name"] for c in size["curve"] if c["kind"] == "trained"]
PARAMS = size["meta"]["measured_params"]

# build run table: (model,dataset,seed) -> primary ; also per (model,dataset) seed-avg
runs = size["runs"]
by_md = defaultdict(dict)   # model -> dataset -> {seed: primary}
ds_meta = {}                # dataset -> (n_classes, imbalance, group, metric)
for r in runs:
    by_md[r["model"]].setdefault(r["dataset"], {})[r["seed"]] = r["primary"]
    ds_meta[r["dataset"]] = (r["n_classes"], r["imbalance_ratio"], r["group"], r["primary_metric"])

datasets = sorted(ds_meta.keys())
seeds = sorted({r["seed"] for r in runs})
assert len(datasets) == 36 and len(seeds) == 3

# seed-averaged per-dataset matrix: model -> np.array(36) aligned to `datasets`
mat = {m: np.array([np.mean([by_md[m][d][s] for s in seeds]) for d in datasets]) for m in TRAINED}

# (1a) per-size seed error bars: suite-mean per seed -> mean/std/se across 3 seeds
s9_seed = {}
for m in TRAINED:
    seed_means = np.array([np.mean([by_md[m][d][s] for d in datasets]) for s in seeds])
    s9_seed[m] = dict(params=PARAMS[m],
                      seed_suite_means=[round(x,4) for x in seed_means.tolist()],
                      mean=float(seed_means.mean()),
                      std=float(seed_means.std(ddof=1)),
                      se=float(seed_means.std(ddof=1)/math.sqrt(len(seeds))))

# (1b) across-dataset bootstrap 95% CI per size (over 36 seed-avg datasets)
s9_boot = {}
for m in TRAINED:
    mean, lo, hi = boot_mean_ci(mat[m])
    s9_boot[m] = dict(params=PARAMS[m], mean=round(mean,4), ci_lo=round(lo,4), ci_hi=round(hi,4))

# (1c) Friedman over 4 trained sizes, N=36 seed-avg datasets
fr_stat, fr_p = stats.friedmanchisquare(*[mat[m] for m in TRAINED])

# average ranks (1 = best/highest primary) per dataset
M = np.vstack([mat[m] for m in TRAINED])          # (4, 36)
ranks = np.apply_along_axis(lambda col: stats.rankdata(-col), 0, M)  # per dataset, higher=rank1
avg_ranks = ranks.mean(axis=1)                     # (4,)
k = len(TRAINED); N = len(datasets)
CD = NEMENYI_Q05[k] * math.sqrt(k*(k+1)/(6*N))

# (1d) pairwise Wilcoxon + Holm
pairs = list(itertools.combinations(TRAINED, 2))
pair_raw = []
pair_info = {}
for a,b in pairs:
    w,p = wilcoxon_safe(mat[a], mat[b])
    wn,tn,ln = win_tie_loss(mat[a], mat[b])
    diff = mat[a]-mat[b]
    md, lo, hi = paired_boot_ci(diff)
    name=f"{a}__vs__{b}"
    pair_raw.append((name,p))
    pair_info[name]=dict(model_a=a, model_b=b, params_a=PARAMS[a], params_b=PARAMS[b],
                         mean_diff=round(md,4), ci_lo=round(lo,4), ci_hi=round(hi,4),
                         wilcoxon_W=w, p_raw=float(p),
                         a_wins=wn, ties=tn, b_wins=ln)
holm_res = holm(pair_raw)
for name in pair_info:
    pair_info[name].update(p_holm=round(holm_res[name]["p_holm"],5),
                           reject_holm=holm_res[name]["reject"])

OUT["S9"] = dict(
    trained_models=TRAINED, params={m:PARAMS[m] for m in TRAINED},
    seed_error_bars=s9_seed,
    across_dataset_bootstrap_ci=s9_boot,
    friedman=dict(stat=float(fr_stat), p=float(fr_p), k=k, N=N, reject=bool(fr_p<0.05)),
    avg_ranks={m:round(float(r),3) for m,r in zip(TRAINED, avg_ranks)},
    nemenyi_CD_0p05=round(float(CD),4),
    pairwise_wilcoxon_holm=pair_info,
)

# CD diagram (Demsar style) — best (lowest avg-rank) on the LEFT
def draw_cd(avg_ranks, names, cd, params, path, title):
    order = list(np.argsort(avg_ranks))     # best (lowest rank) first
    ranks_o = [float(avg_ranks[i]) for i in order]
    labels_o = [f"{names[i]} ({params[names[i]]/1e6:.2f}M)  r={avg_ranks[i]:.2f}" for i in order]
    n = len(names); lowv, highv = 1, n
    half = (n + 1) // 2
    fig, ax = plt.subplots(figsize=(9, 0.55*n + 1.7))
    ax.set_xlim(lowv - 1.6, highv + 1.6)
    ax.set_ylim(-(0.4 + (half) * 0.32 + 0.3), 0.85)
    ax.invert_xaxis()                       # rank 1 (best) on the LEFT
    # top scale
    ax.plot([lowv, highv], [0, 0], "k", lw=1.3)
    for r in range(lowv, highv + 1):
        ax.plot([r, r], [0, 0.05], "k", lw=1)
        ax.text(r, 0.10, str(r), ha="center", va="bottom", fontsize=9)
    y0, dy = -0.45, -0.32
    # left labels = better half
    for i in range(half):
        r = ranks_o[i]; y = y0 + i * dy
        ax.plot([r, r], [0, y], "k", lw=1)
        ax.plot([r, lowv - 1.5], [y, y], "k", lw=1)
        ax.text(lowv - 1.55, y, labels_o[i], ha="left", va="center", fontsize=9)
    # right labels = worse half
    for j, i in enumerate(range(half, n)):
        r = ranks_o[i]; y = y0 + j * dy
        ax.plot([r, r], [0, y], "k", lw=1)
        ax.plot([r, highv + 1.5], [y, y], "k", lw=1)
        ax.text(highv + 1.55, y, labels_o[i], ha="right", va="center", fontsize=9)
    # CD bar (top-left)
    ax.plot([lowv, lowv + cd], [0.45, 0.45], "k", lw=3)
    ax.plot([lowv, lowv], [0.42, 0.48], "k", lw=1)
    ax.plot([lowv + cd, lowv + cd], [0.42, 0.48], "k", lw=1)
    ax.text(lowv + cd / 2, 0.52, f"CD = {cd:.3f}", ha="center", va="bottom", fontsize=9)
    # clique bars: maximal runs of consecutive models within CD
    ylev = -0.13
    i = 0
    while i < n:
        far = i
        for j in range(i + 1, n):
            if abs(ranks_o[i] - ranks_o[j]) < cd:
                far = j
        if far > i:
            ax.plot([ranks_o[i] - 0.03, ranks_o[far] + 0.03], [ylev, ylev],
                    "k", lw=5, solid_capstyle="round")
            ylev -= 0.07
        i += 1
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

cd_path=f"{RES}/cd_diagram_size_scaling.png"
draw_cd(avg_ranks, TRAINED, CD, PARAMS, cd_path,
        "Critical-difference diagram — S9 trained sizes (N=36 datasets, seed-avg, primary metric)\n"
        "lower avg-rank = better; bar = not sig. different (Nemenyi); claims backed by Wilcoxon-Holm in text")
OUT["S9"]["cd_diagram_png"]=cd_path

# ======================================================================= #
# S8 — spread benchmark (released vs step-3000)
# ======================================================================= #
sr = spread["runs"]
sby = defaultdict(dict)   # model -> dataset -> {seed: dict(primary,bacc,nclass,group,imb,minrec)}
for r in sr:
    sby[r["model"]].setdefault(r["dataset"], {})[r["seed"]] = r
sdatasets = sorted({r["dataset"] for r in sr})
sseeds = sorted({r["seed"] for r in sr})
assert len(sdatasets)==36

def seedavg(model, dataset, key):
    return float(np.mean([sby[model][dataset][s][key] for s in sseeds]))

# primary per-dataset (seed-avg) vectors
rel_prim = np.array([seedavg("released",d,"primary") for d in sdatasets])
st_prim  = np.array([seedavg("step-3000",d,"primary") for d in sdatasets])

# (2a) paired Wilcoxon on full primary + win/tie/loss + per-model bootstrap CI
w,p = wilcoxon_safe(rel_prim, st_prim)
wn,tn,ln = win_tie_loss(rel_prim, st_prim)   # released wins / tie / step wins
rel_mean,rel_lo,rel_hi = boot_mean_ci(rel_prim)
st_mean,st_lo,st_hi    = boot_mean_ci(st_prim)
dmean,dlo,dhi = paired_boot_ci(rel_prim-st_prim)
OUT["S8_overall_primary"]=dict(
    metric="mixed primary (roc_auc binary / balanced_acc multiclass) — DE-MIXED below",
    released=dict(mean=round(rel_mean,4),ci_lo=round(rel_lo,4),ci_hi=round(rel_hi,4)),
    step3000=dict(mean=round(st_mean,4),ci_lo=round(st_lo,4),ci_hi=round(st_hi,4)),
    paired_diff=dict(mean=round(dmean,4),ci_lo=round(dlo,4),ci_hi=round(dhi,4)),
    wilcoxon_W=w, p=float(p),
    released_wins=wn, ties=tn, step_wins=ln, n=len(sdatasets),
)

# (2b) DE-MIX: binary ROC-AUC vs multiclass balanced-acc
groups_of = {d: sby["released"][d][sseeds[0]]["group"] for d in sdatasets}
bin_ds = [d for d in sdatasets if groups_of[d]=="binary"]
mc_ds  = [d for d in sdatasets if groups_of[d]!="binary"]

def subset_block(ds_list, key, label, chance_note):
    rel=np.array([seedavg("released",d,key) for d in ds_list])
    st =np.array([seedavg("step-3000",d,key) for d in ds_list])
    w,p=wilcoxon_safe(rel,st); wn,tn,ln=win_tie_loss(rel,st)
    rm,rl,rh=boot_mean_ci(rel); sm,sl,sh=boot_mean_ci(st)
    dm,dl,dh=paired_boot_ci(rel-st)
    return dict(metric=label, chance_baseline=chance_note, n_datasets=len(ds_list),
        released=dict(mean=round(rm,4),ci_lo=round(rl,4),ci_hi=round(rh,4)),
        step3000=dict(mean=round(sm,4),ci_lo=round(sl,4),ci_hi=round(sh,4)),
        paired_diff=dict(mean=round(dm,4),ci_lo=round(dl,4),ci_hi=round(dh,4)),
        wilcoxon_W=w,p=float(p),released_wins=wn,ties=tn,step_wins=ln)

OUT["S8_demixed"]=dict(
    binary_roc_auc=subset_block(bin_ds,"roc_auc","ROC-AUC (binary)","0.5"),
    multiclass_balanced_acc=subset_block(mc_ds,"balanced_accuracy",
                                         "balanced accuracy (multiclass)","1/n_classes (varies)"),
)

# (2c) adjusted balanced accuracy across ALL tasks (chance-corrected, cross-task comparable)
def adj_bacc(model, d):
    vals=[]
    for s in sseeds:
        r=sby[model][d][s]
        c=r["n_classes"]; vals.append((r["balanced_accuracy"]-1.0/c)/(1.0-1.0/c))
    return float(np.mean(vals))
rel_adj=np.array([adj_bacc("released",d) for d in sdatasets])
st_adj =np.array([adj_bacc("step-3000",d) for d in sdatasets])
w,p=wilcoxon_safe(rel_adj,st_adj); wn,tn,ln=win_tie_loss(rel_adj,st_adj)
rm,rl,rh=boot_mean_ci(rel_adj); sm,sl,sh=boot_mean_ci(st_adj)
dm,dl,dh=paired_boot_ci(rel_adj-st_adj)
OUT["S8_adjusted_balanced_acc_all_tasks"]=dict(
    metric="adjusted balanced accuracy = (bacc - 1/C)/(1 - 1/C); 0=chance,1=perfect; cross-task aggregate over 36",
    released=dict(mean=round(rm,4),ci_lo=round(rl,4),ci_hi=round(rh,4)),
    step3000=dict(mean=round(sm,4),ci_lo=round(sl,4),ci_hi=round(sh,4)),
    paired_diff=dict(mean=round(dm,4),ci_lo=round(dl,4),ci_hi=round(dh,4)),
    wilcoxon_W=w,p=float(p),released_wins=wn,ties=tn,step_wins=ln,n=len(sdatasets))

# (2d) log_loss — not obtainable (no stored probabilities)
OUT["S8_log_loss"]=dict(available=False,
    reason="No predicted probabilities stored in spread_benchmark.json runs (only roc_auc/balanced_accuracy/per_class_recall). "
           "log_loss requires per-query class probabilities; re-running eval is out of scope (offline/no-GPU). "
           "Recommend persisting predict_proba in the harness to enable a proper scoring rule next run.")

# (2e) minority-collapse Spearman: per model, two SEPARATE correlations
def spearman_block(model):
    imb=np.array([sby[model][d][sseeds[0]]["imbalance_ratio"] for d in sdatasets])
    nc =np.array([sby[model][d][sseeds[0]]["n_classes"] for d in sdatasets])
    mr =np.array([seedavg(model,d,"min_class_recall") for d in sdatasets])
    rho_i,p_i=stats.spearmanr(imb,mr)
    rho_c,p_c=stats.spearmanr(nc,mr)
    return dict(
        spearman_imbalance_vs_minrecall=dict(rho=round(float(rho_i),4),p=round(float(p_i),5)),
        spearman_nclasses_vs_minrecall=dict(rho=round(float(rho_c),4),p=round(float(p_c),5)),
        n=len(sdatasets))
OUT["S8_minority_collapse_spearman"]=dict(
    released=spearman_block("released"), step3000=spearman_block("step-3000"))

# ======================================================================= #
# S5 — RAG ablation iv (hybrid+TabICL) vs iii (hybrid)
# ======================================================================= #
pq=s5["per_query"]
all_qids=list(pq["iii_hybrid"].keys())
# Ranking-discriminating subset (q31-q42): ids come straight from metrics.json so this
# tracks whatever the RAG eval declares; falls back to [] if the field is absent.
ranking_ids=[q for q in s5.get("ranking_subset_ids", []) if q in pq["iii_hybrid"]]

def s5_block(qid_list, keys):
    """Paired iv(hybrid+TabICL) - iii(hybrid) over the given queries: bootstrap CI + sign test."""
    out={}
    for key in keys:
        iii=np.array([pq["iii_hybrid"][q]["metrics"][key] for q in qid_list])
        iv =np.array([pq["iv_hybrid_tabicl"][q]["metrics"][key] for q in qid_list])
        diff=iv-iii
        dm,dl,dh=paired_boot_ci(diff)
        pos=int((diff>1e-9).sum()); neg=int((diff<-1e-9).sum()); ties=int((np.abs(diff)<=1e-9).sum())
        nn=pos+neg
        sign_p=float(stats.binomtest(min(pos,neg), nn, 0.5, alternative="two-sided").pvalue) if nn>0 else 1.0
        out[key]=dict(iii_mean=round(float(iii.mean()),4), iv_mean=round(float(iv.mean()),4),
                      delta_mean=round(dm,4), ci_lo=round(dl,4), ci_hi=round(dh,4),
                      ci_crosses_zero=bool(dl<=0<=dh),
                      sign_test=dict(iv_better=pos, iii_better=neg, ties=ties, p=round(sign_p,5)))
    return out

FULL_KEYS=["precision@10","ndcg@10","mrr@10","precision@5","ndcg@5"]
RANK_KEYS=["precision@10","ndcg@10","mrr@10"]
s5_res=s5_block(all_qids, FULL_KEYS)
OUT["S5_tabicl_channel_iv_vs_iii"]=dict(
    n_queries=len(all_qids), metrics=s5_res,
    ranking_subset=dict(
        note="Discriminating subset (q31-q42: paraphrase/free-text/filter-weak) where ranking is actually "
             "exercised rather than tautologically prefilterable; ids from metrics.json ranking_subset_ids.",
        n_queries=len(ranking_ids), query_ids=ranking_ids,
        metrics=s5_block(ranking_ids, RANK_KEYS) if ranking_ids else {}),
)

# ======================================================================= #
json.dump(OUT, open(f"{RES}/significance_stats.json","w"), indent=2)

# ---- print summary ----
def fmt_ci(d): return f"{d['mean']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]"
print("="*70); print("S9 SIZE SCALING"); print("="*70)
print(f"Friedman: chi2={fr_stat:.2f} p={fr_p:.3e} reject={fr_p<0.05}  (k={k}, N={N})")
print(f"avg ranks (1=best): "+", ".join(f"{m}={r:.2f}" for m,r in zip(TRAINED,avg_ranks)))
print(f"Nemenyi CD(0.05)={CD:.3f}")
print("seed error bars (suite-mean across 3 seeds):")
for m in TRAINED:
    e=s9_seed[m]; print(f"  {m:11s} {e['params']/1e6:5.2f}M  mean={e['mean']:.4f} se={e['se']:.4f}")
print("across-dataset bootstrap 95% CI:")
for m in TRAINED:
    b=s9_boot[m]; print(f"  {m:11s} {b['mean']:.4f} [{b['ci_lo']:.4f},{b['ci_hi']:.4f}]")
print("pairwise Wilcoxon-Holm:")
for name,info in pair_info.items():
    print(f"  {info['model_a']:11s} vs {info['model_b']:11s} "
          f"Δ={info['mean_diff']:+.4f} [{info['ci_lo']:+.4f},{info['ci_hi']:+.4f}] "
          f"p={info['p_raw']:.4f} p_holm={info['p_holm']:.4f} reject={info['reject_holm']} "
          f"(W/T/L {info['a_wins']}/{info['ties']}/{info['b_wins']})")

print("="*70); print("S8 SPREAD (released vs step-3000)"); print("="*70)
o=OUT["S8_overall_primary"]
print(f"OVERALL primary  released {fmt_ci(o['released'])}  step3000 {fmt_ci(o['step3000'])}")
print(f"  paired Δ {fmt_ci(o['paired_diff'])}  Wilcoxon p={o['p']:.3e}  W/T/L {o['released_wins']}/{o['ties']}/{o['step_wins']}")
for k2,blk in OUT["S8_demixed"].items():
    print(f"DEMIX {blk['metric']} (n={blk['n_datasets']}, chance={blk['chance_baseline']})")
    print(f"  released {fmt_ci(blk['released'])}  step3000 {fmt_ci(blk['step3000'])}")
    print(f"  paired Δ {fmt_ci(blk['paired_diff'])}  Wilcoxon p={blk['p']:.3e}  W/T/L {blk['released_wins']}/{blk['ties']}/{blk['step_wins']}")
a=OUT["S8_adjusted_balanced_acc_all_tasks"]
print(f"ADJ-BACC (all 36) released {fmt_ci(a['released'])} step3000 {fmt_ci(a['step3000'])} Δ {fmt_ci(a['paired_diff'])} p={a['p']:.3e}")
print("minority-collapse Spearman:")
for m in ["released","step3000"]:
    sb=OUT["S8_minority_collapse_spearman"][m]
    i=sb["spearman_imbalance_vs_minrecall"]; c=sb["spearman_nclasses_vs_minrecall"]
    print(f"  {m:9s} imb~minrec rho={i['rho']:+.3f} p={i['p']:.4f} | nclass~minrec rho={c['rho']:+.3f} p={c['p']:.4f}")

print("="*70); print(f"S5 RAG (iv hybrid+TabICL vs iii hybrid) — FULL SET n={len(all_qids)}"); print("="*70)
for key,d in s5_res.items():
    print(f"  {key:12s} iii={d['iii_mean']:.4f} iv={d['iv_mean']:.4f} "
          f"Δ={d['delta_mean']:+.4f} CI[{d['ci_lo']:+.4f},{d['ci_hi']:+.4f}] crosses0={d['ci_crosses_zero']} "
          f"sign(iv>/=/<: {d['sign_test']['iv_better']}/{d['sign_test']['ties']}/{d['sign_test']['iii_better']}) p={d['sign_test']['p']:.4f}")
rs=OUT["S5_tabicl_channel_iv_vs_iii"]["ranking_subset"]
print(f"-- RANKING SUBSET (q31-q42) n={rs['n_queries']} --")
for key,d in rs["metrics"].items():
    print(f"  {key:12s} iii={d['iii_mean']:.4f} iv={d['iv_mean']:.4f} "
          f"Δ={d['delta_mean']:+.4f} CI[{d['ci_lo']:+.4f},{d['ci_hi']:+.4f}] crosses0={d['ci_crosses_zero']} "
          f"sign(iv>/=/<: {d['sign_test']['iv_better']}/{d['sign_test']['ties']}/{d['sign_test']['iii_better']}) p={d['sign_test']['p']:.4f}")
print("\nWROTE", f"{RES}/significance_stats.json")
print("WROTE", cd_path)
