#!/usr/bin/env python3
"""Build the S18 scored-baseline analysis from per-dataset predictions.jsonl.

Reads <base>/<ds>__<variant>/predictions.jsonl for the 5 mined datasets, computes:
  - per-dataset means + percentile bootstrap 95% CI on answer_score / source_recall /
    source_f1 / combined_reward (+ source_precision for the over-citation read);
  - a headline split by ANSWER FAMILY {number, short-categorical, long-free-text}
    pooled across the 5 datasets, suppressing any cell with n<15;
  - for long-free-text: exact-match rate alongside the soft token-F1 (answer_score).

Emits a markdown section to stdout (paste/append into eval/qa/datasets/REPORT.md).
"""
import json, re, sys
from pathlib import Path
import numpy as np

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/qa/results/s18")
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "singlepass"
DATASETS = ["fund_fee", "entity", "legal_clause", "deal_point", "glossary"]

def boot_ci(vals, n_boot=10000, seed=42, alpha=0.05):
    a = np.asarray(vals, float)
    if a.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    means = a[idx].mean(axis=1)
    return (float(np.percentile(means, 100*alpha/2)),
            float(np.percentile(means, 100*(1-alpha/2))))

def mean(vals):
    return float(np.mean(vals)) if len(vals) else float("nan")

def norm_text(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())

def family_of(it):
    at = it["answer_type"]
    if at in ("number", "date"):
        return "number/date"          # verbatim-exact (numeric tolerance / ISO equality)
    if at == "bool":
        return "short-categorical"
    ntok = len(str(it["gold_answer"]).split())
    return "short-categorical" if ntok <= 4 else "long-free-text"

def load(ds):
    p = BASE / f"{ds}__{VARIANT}" / "predictions.jsonl"
    if not p.exists():
        return []
    out = []
    for ln in open(p):
        if ln.strip():
            out.append(json.loads(ln))
    return out

def metrics(items, key):
    return [it["reward"][key] for it in items]

def exact_match(it):
    """Strict exact-match. number/date/bool/list/table -> answer_correct (0/1 bar);
    text -> normalized full-string equality of predicted answer_text vs gold."""
    at = it["answer_type"]
    if at != "text":
        return 1.0 if it["reward"]["answer_correct"] else 0.0
    pred = (it.get("predicted_answer") or {}).get("answer_text", "")
    return 1.0 if norm_text(pred) == norm_text(it["gold_answer"]) and norm_text(it["gold_answer"]) else 0.0

def fmt(v):
    return "nan" if v != v else f"{v:.3f}"

def ci(vals):
    lo, hi = boot_ci(vals)
    return f"[{fmt(lo)}, {fmt(hi)}]"

# ---- load all ----
all_items = []
per_ds = {}
for ds in DATASETS:
    its = load(ds)
    per_ds[ds] = its
    all_items.extend(its)

print(f"## Scored baseline (S18) — variant={VARIANT}\n")
print(f"Loaded {sum(len(v) for v in per_ds.values())} scored items across "
      f"{sum(1 for v in per_ds.values() if v)} datasets.\n")

# ---- per-dataset table ----
print("### Per-dataset (single-pass, llama3:8b)\n")
print("| Dataset | n | answer-score [95% CI] | source-recall [95% CI] | "
      "source-precision | source-F1 [95% CI] | combined [95% CI] |")
print("|---|---|---|---|---|---|---|")
for ds in DATASETS:
    its = per_ds[ds]
    if not its:
        print(f"| {ds} | 0 | (missing) |  |  |  |  |")
        continue
    a = metrics(its, "answer_score")
    sr = metrics(its, "source_recall")
    sp = metrics(its, "source_precision")
    sf = metrics(its, "source_f1")
    cb = metrics(its, "combined_reward")
    print(f"| {ds} | {len(its)} | {fmt(mean(a))} {ci(a)} | {fmt(mean(sr))} {ci(sr)} | "
          f"{fmt(mean(sp))} | {fmt(mean(sf))} {ci(sf)} | {fmt(mean(cb))} {ci(cb)} |")

# ---- family split (pooled), suppress n<15 ----
print("\n### Headline split by answer family (pooled across all 5 datasets)\n")
print("Families: **number/date** (verbatim-exact: numeric within tolerance / ISO "
      "date equality) · **short-categorical** (bool + text golds ≤4 tokens: codes, "
      "statuses, labels) · **long-free-text** (text golds ≥5 tokens: clauses, "
      "definitions, paragraphs). Cells with n<15 are suppressed.\n")
print("| Family | n | answer-score (soft) [95% CI] | exact-match | "
      "source-recall [95% CI] | source-F1 [95% CI] | combined [95% CI] |")
print("|---|---|---|---|---|---|---|")
fams = {}
for it in all_items:
    fams.setdefault(family_of(it), []).append(it)
for fam in ["number/date", "short-categorical", "long-free-text"]:
    its = fams.get(fam, [])
    if len(its) < 15:
        print(f"| {fam} | {len(its)} | (suppressed n<15) |  |  |  |  |")
        continue
    a = metrics(its, "answer_score")
    em = [exact_match(it) for it in its]
    sr = metrics(its, "source_recall")
    sf = metrics(its, "source_f1")
    cb = metrics(its, "combined_reward")
    print(f"| {fam} | {len(its)} | {fmt(mean(a))} {ci(a)} | {fmt(mean(em))} | "
          f"{fmt(mean(sr))} {ci(sr)} | {fmt(mean(sf))} {ci(sf)} | {fmt(mean(cb))} {ci(cb)} |")

# ---- raw numbers block for prose / sanity ----
print("\n<!-- raw aggregates for prose:")
print(f"overall n={len(all_items)} "
      f"ans={fmt(mean(metrics(all_items,'answer_score')))} "
      f"srcR={fmt(mean(metrics(all_items,'source_recall')))} "
      f"srcP={fmt(mean(metrics(all_items,'source_precision')))} "
      f"srcF1={fmt(mean(metrics(all_items,'source_f1')))} "
      f"comb={fmt(mean(metrics(all_items,'combined_reward')))}")
for ds in DATASETS:
    its = per_ds[ds]
    if not its:
        continue
    print(f"  {ds}: n={len(its)} "
          f"ans={fmt(mean(metrics(its,'answer_score')))} "
          f"acc={fmt(mean([1.0 if it['reward']['answer_correct'] else 0.0 for it in its]))} "
          f"srcR={fmt(mean(metrics(its,'source_recall')))} "
          f"srcP={fmt(mean(metrics(its,'source_precision')))} "
          f"srcF1={fmt(mean(metrics(its,'source_f1')))} "
          f"comb={fmt(mean(metrics(its,'combined_reward')))}")
for fam, its in fams.items():
    em = [exact_match(it) for it in its]
    print(f"  fam {fam}: n={len(its)} "
          f"ans={fmt(mean(metrics(its,'answer_score')))} exact={fmt(mean(em))} "
          f"srcR={fmt(mean(metrics(its,'source_recall')))} "
          f"srcF1={fmt(mean(metrics(its,'source_f1')))}")
print("-->")
