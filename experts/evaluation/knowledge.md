# evaluation-expert knowledge base

**Scope:** Rigorous ML & retrieval evaluation methodology — metric selection (balanced accuracy, ROC-AUC,
precision/recall/MRR/nDCG), statistical significance and accuracy-spread/distribution analysis with small
sample counts, ablation & scaling-study design, and reproducible MLflow-logged benchmark reports. Owns
*how to measure* (not dataset curation, model internals, or the retrieval pipeline).

## Summary (what this expert currently knows)
**Metric selection.** Per task type: **binary → ROC-AUC** (+ **PR-AUC**/average-precision under imbalance);
**multiclass → balanced accuracy (macro-recall, interpretable headline) + log-loss (proper scoring rule,
calibration-aware)**, optionally ROC-AUC OvR-macro. **Always report per-class recall** (class × dataset
heatmap) to expose minority/many-class collapse — the core S8 ask. ROC-AUC is rank-only and **not** a proper
scoring rule; log-loss/Brier are. This matches TabArena (binary=AUC, multiclass=log-loss) while adding the
human-readable balanced-accuracy view.

**Significance with small N.** Two models → **Wilcoxon signed-rank** over per-dataset paired scores
(Demšar 2006). 3+ models → **Friedman + critical-difference diagram**, but make the *claims* with **pairwise
Wilcoxon + Holm**, not the Nemenyi mean-ranks post-hoc (Benavoli 2016: mean-ranks verdicts flip when the
model pool changes). Non-parametric tests are low-power with few datasets (~10 floor); **S8's ~30+ datasets
is a solid base**. Tooling: `autorank`, `scikit-posthocs.critical_difference_diagram`, `scipy.stats`.

**Aggregation precedents.** TabArena (51 datasets): Elo calibrated to default RF=1000 + 100-bootstrap 95% CIs,
**normalized score** (best=1/median=0/clip<0, averaged), average + harmonic-mean rank, post-hoc ensembling.
TALENT (300+ datasets): 15 seeds, average rank/SGM/PAMA, Wilcoxon-Holm + CD diagrams. For zero-shot S8, borrow
**normalized-score + average-rank + bootstrap-CIs**; skip Elo/ensembling.

**Accuracy-spread.** Report mean/std/min/median/IQR + ranked per-dataset table; visualize with box/violin +
strip plot and a ranked bar with bootstrap CIs; per-class heatmap. Report the *distribution*, not the mean.

**RAG eval (S5).** Percentile **bootstrap over the ~30 queries** (1k–10k resamples) for CIs on P@k/nDCG@k/MRR;
**paired bootstrap** for A/B. ~30 queries ⇒ wide CIs (IR floor ≈ 50 topics) → detect only large effects;
consistent with the locked "TabICL channel washes out" conclusion. Programmatic GT ⇒ plain bootstrap is fine.

**Scaling (S9).** Scaling laws are clean for **loss on log-log over many orders of magnitude**; **accuracy is
bounded/noisy/saturating** and our ~4 trained sizes + released anchor only show a *trend*, not a fittable
exponent. Plot accuracy vs param-count on a **log x-axis (linear y)** with error bars; overlay a fit only if
monotone (report R²); show the released anchor as a *separate* marker (different compute budget) + a SOTA
reference line. **Compute-matched pitfall:** fixed step budget undertrains big models (Chinchilla couples
params↔tokens) → document that the curve is "accuracy at fixed prior+steps". Hold prior/steps/suite/context/
seeds fixed; vary only size. Tabular-FM literature scales data/context, not param-count → frame S9 as a
honest tiny-scale method demo, far below SOTA.

**MLflow schema.** One experiment per study (`S8_zeroshot_eval`, `S9_size_sweep`); **params** = config incl.
`param_count` + architecture knobs + seeds; **tags** = `git_commit`/`ckpt_path`/`suite_version`/`phase`/
`model_source`; **metrics** = per-dataset balanced_acc/roc_auc/log_loss (`step`=dataset idx) + aggregates
(mean/std/min/iqr/min_class_recall); **artifacts** = results.{json,csv}, spread plot, CD diagram, checkpoint.
Pattern A (one run per model×suite) for summaries / Pattern B (nested per-dataset) for drill-down. Rebuild the
matrix via `mlflow.search_runs(filter_string=...)`. Reuse the project's no-op-safe `mlops/tracking.py` on
`node1` (MLflow 2.22.5, SSH-tunnelled); log the released anchor as a run too.

## S10.3 applied results (significance backbone, 2026-06-23)
All three headline claims now carry CIs + a paired significance verdict (recomputed offline from existing
per-run artifacts; `tabicl_repro/compute_significance.py` → `significance_stats.json` + CD png):
- **S9 size effect survives.** Friedman χ²(3)=69.9, p=4.5e-15; **all 6 pairwise Wilcoxon-Holm significant**;
  smallest→largest +0.213 (35/36, p_Holm<1e-4); **8.09M dip is statistically real** (2.57M>8.09M, p_Holm=0.005).
  Key nuance: seed SE ≤0.003 but unpaired across-dataset CIs overlap → signal is paired-only. Nemenyi CD (0.782)
  ties the 3 larger models while Wilcoxon-Holm separates all — a live demo of the Benavoli point.
- **S8 released≫step-3000 survives**, Δ=+0.242 [+0.168,+0.322], p=5.8e-11, 35/0/1. **De-mixed:** binary
  ROC-AUC Δ=+0.047 (p=3e-5), multiclass balanced-acc Δ=+0.417 (p=3.8e-6, 19/0) — the gap is **almost entirely
  multiclass** (step-3000 = good binary ranker, multiclass-collapsed to bacc 0.43). Cross-task aggregate via
  **adjusted balanced accuracy** (released 0.681 vs step 0.350, p=9.6e-10). **log_loss not recoverable** (no
  stored probs). Minority collapse has two distinct drivers: released→**imbalance** (ρ=−0.42, p=0.011),
  step-3000→**#classes** (ρ=−0.75, p<1e-4) — reported as separate Spearman correlations.
- **S5 "no detectable TabICL lift" survives** (UPDATED 42-query, see below). S5 now **logged to MLflow**
  (`tabcl-rag-eval`, Pattern A, idempotent).

## S5 recompute on grown 42-query set (2026-06-24) — "no lift" holds, sharper
RAG eval grew 30→42 (added ranking-discriminating q31–q42). Recomputed ONLY the S5 block of
`significance_stats.json` from the new `eval/results/metrics.json` (S8/S9 verified byte-identical;
`compute_significance.py` S5 section refactored to a reusable `s5_block(qids, keys)` + a ranking-subset
panel keyed on `metrics.json:ranking_subset_ids`). Means reconcile exactly with `aggregate` /
`aggregate_ranking_subset`. Δ = iv(hybrid+TabICL) − iii(hybrid):
- **Full set (n=42):** P@10 Δ=−0.031 CI[−0.060,−0.002] **excludes 0** (sign p=0.022); nDCG@10 Δ=−0.022
  CI[−0.042,−0.002] **excludes 0** (p=0.004); MRR@10 Δ=−0.005 CI[−0.017,+0.006] crosses 0 (p=0.625).
- **Ranking subset (q31–q42, n=12):** P@10 Δ=−0.025 CI[−0.100,+0.050] (p=0.45); nDCG@10 Δ=−0.019
  CI[−0.072,+0.036] (p=0.18); MRR@10 Δ=−0.005 CI[−0.032,+0.024] (p=1.0) — **all cross 0**.
- **Honest verdict:** "no detectable TabICL **lift**" still holds *everywhere* — every Δ≤0, iv is **never**
  significantly better than iii. The larger set has more power, so on the full set the channel is now a
  **small but statistically detectable NEGATIVE** on P@10/nDCG@10 (CIs exclude 0) — a tiny drag, not a help.
  On the discriminating ranking subset (where ranking is actually exercised) the effect is **indistinguishable
  from 0**. Net: the lock-in decision to **drop/zero-weight the TabICL channel is reinforced** (it adds nothing,
  and mildly hurts broad precision). Do NOT restate the old "all CIs cross 0" — that was the 30-query result.

## A2 retraction — S9 dip is GONE (2026-06-24, on-recipe size set, offline recompute)
The off-recipe 2.57M=`step-3000` point was replaced by an on-recipe **2.02M sibling `p2019690`** (node1
re-ran `size_scaling.{json,md,png}`). Recomputed the S9 significance block ONLY (S8/S5 spliced back from
backup — the full-script re-run also picked up an independently-grown `eval/results/metrics.json`, now
**42 queries** not 30, which would have silently changed S5 → reverted). New S9 (in `significance_stats.json`):
- Curve now **strictly monotone**: 0.473 → 0.552 → 0.592 → 0.686. **Friedman χ²(3)=70.6, p=3.1e-15**.
- **Avg-ranks monotone in size**: p20756106 1.31 < p8093914 2.17 < p2019690 2.75 < p535194 3.78 (no inversion).
- **All 6 pairwise Wilcoxon-Holm significant, each larger beats each smaller.** Critically the old "dip"
  pair flips: **8.09M > 2.02M** (Δ=+0.040, 27/9 wins, p_Holm=8e-4). The prior "**8.09M dip is statistically
  real / 2.57M>8.09M / larger-models-more-undertrained**" claim was an **artifact of the off-recipe point and
  no longer holds** — retracted everywhere in `significance_stats.json` + `size_scaling.md`.
- `compute_significance.py` was **de-hardcoded**: `TRAINED` now reads `[c.name for c in curve if kind=='trained']`,
  so it survives any size-set regen. CD diagram regenerated (monotone ranks) and copied to `report/figures/`.
- **De-mix (B1) on the new set:** binary-AUC slice is near-flat/noisy in the 2–8M middle (0.809 vs 0.807);
  **multiclass-bacc slice is strictly monotone** (0.228→0.323→0.400→0.538) — the clean size signal is multiclass.
- The node1 regen of `size_scaling.md` had **clobbered** my earlier B1 de-mix + B5 no-grad wording + the whole
  stats section → all re-applied (de-mix table keyed on p2019690, no-grad reworded, new monotone backbone).
- **RESIDUAL (not my scoped artifacts):** the **report tree still cites the refuted dip** — `report/report.tex`
  (L1200,1561,1568), `report/report.md` (L932), `report/sections/05_training.md`, `06_results.md` (L174),
  `02_architecture.md` still say "8.09M dip is statistically real" / step-3000=2.57M as the curve point. Flag to
  PM/report owner to regenerate from the new json. Also: `significance_stats.json` S5 block is now **stale**
  (30 queries) vs the grown 42-query `metrics.json` — rag-expert/PM should recompute S5 deliberately.

## Audit remediation (2026-06-24, offline from JSON, no GPU)
- **B1 metric de-mix now in the .md headlines (was buried/missing).** `spread_benchmark.md` headline now
  surfaces the de-mixed S8 panel right under the mixed-0.869 spread table: binary ROC-AUC (released 0.895 /
  step-3000 0.848, n=17), multiclass balanced-acc (0.845 / 0.428, n=19), adjusted balanced-acc cross-task
  aggregate (0.681 / 0.350), + an honest sentence that 0.869 averages two chance baselines and is not a clean
  magnitude. `size_scaling.md` gets a new **additive** "De-mixed scaling" section: per-size binary-AUC vs
  multiclass-bacc (0.54M 0.747/0.228 · 2.57M 0.848/0.428 · 8.09M 0.807/0.400 · 20.76M 0.851/0.538 · released
  0.895/0.845); smallest→largest de-mixed = **+0.105 binary AUC / +0.310 mc bacc** vs the blended **+0.213**.
  Section ships a reusable `demix()` (splits on `per_dataset[*].primary_metric`: roc_auc⇒binary, balanced_accuracy⇒
  multiclass) so it survives the in-flight size-sweep regen (run `p2019690`, 2.57M→2.02M). All numbers reconcile
  exactly with `S8_demixed`/`S8_adjusted_balanced_acc_all_tasks` in `significance_stats.json`.
- **B5 no-grad wording corrected in BOTH .md files.** Replaced the overstated "model weights byte-identical
  before/after" with the actual mechanism: a **3-moment statistical checksum** (`param_checksum`, run_spread_benchmark.py:133-153
  — per-tensor sum, sum-of-squares, numel in f64, hashed), taken **after-fit (L173)** and **after-predict (L180)**,
  cross-run baseline bootstrapped from the **first run's after-fit hash (:515-516)** → runs 2..N verify
  "after-fit == after-predict AND after-fit constant across all runs". Flagged it is NOT a byte comparison.
  Substance unchanged: 216/216 (spread) + 540/540 (size) runs `weights_unchanged`.

## Seek-knowledge 2026-06-25 — channel-isolated retrieval-lift eval + paired-panel/reward-bias methodology
Two new design entries (no new runs; methodology to unblock O12/S20 and O13/S19):
- **Channel-isolated, LLM-free retrieval-lift A/B (O12/S20).** Measure the TabICL *retrieval* channel as
  `iv_hybrid_tabicl`(ON) vs `iii_hybrid`(OFF) in `eval/run_eval.py` — parse-once, vary only `use_tabicl`,
  DV = per-query nDCG@k/P@k (recall@k only on small-|GT|), **no chatbot in the loop**. **Cannot** use the
  mined QA sets: `eval/qa/mine.py` forces the row's verbatim unique key into every question → FTS resolves
  it trivially → recall is **null-by-construction**. Use a **key-free, paraphrased, multi-row** query set
  (`RANKING_QUERY_IDS` template; |GT|≥2 same-table). Stats: paired **bootstrap** CI + **randomization**
  (sign-flip) p (Smucker 2007: randomization/bootstrap ≈ t-test), win/loss/tie + a pre-registered
  **win-rate MDE** (two-sided sign test, α=.05, power .80: detectable win-rate ≥0.87 @n=12, ≥0.71 @n=42).
  **Pre-register the O4 null** — flat/slightly-negative ON−OFF is the honest expected result, not a
  surprise; a null at n=12 only rules out a ~10/12 sweep (report MDE, never "no effect").
- **Paired panel stats + reward extraction-bias audit (O13/S19).** Gap-fill over s10-3: **McNemar's test**
  for paired **binary** correctness (`answer_correct`) — discordant cells only, b~Binom(b+c,0.5), **exact**
  binomial when discordant<25 else continuity-corrected χ² (Dietterich 1998). McNemar=binary,
  **Wilcoxon=continuous** reward; **block by dataset** (per-dataset McNemar + Cochran–Mantel–Haenszel, or
  per-dataset accuracy + Wilcoxon-over-datasets → Friedman+Wilcoxon-Holm for ≥3, cite s10-3). **Audit
  `eval/qa/reward.py` first:** its bool cue-regexes + first-number-in-prose heuristic are phrasing-tuned and
  `CORRECT_BAR≈0.999` makes an **extraction miss indistinguishable from a wrong answer**; the real lever is
  the **typed-field fill-rate** (extractor prefers `value_*`, falls back to brittle regex). Hold gold fixed,
  vary surface form, measure per-model FN-rate + fill-rate; sensitivity-check the ranking against a widened
  extractor **before** any "best answerer" claim.

## S18 applied results (mined real-data QA scored baseline, 2026-06-25)
Scored all 5 mined real-data QA sets (485 items: fund_fee 100, entity 100, legal_clause 100,
deal_point 97, glossary 88) with the programmatic typed reward on node1 (llama3:8b, gen-local over
the rebuilt 9 953-row index, TabICL OFF, reranker ON; `TABCL_CHAT_NUM_PREDICT=1024` for the 3
long-text sets). **10 FINISHED MLflow runs** in `tabcl-qa-eval`:
`qa-eval--llama3_8b--{singlepass,agentic}--{ds}`, corpus_hash `321f6e7cce6b9303`. Write-up appended
to `eval/qa/datasets/REPORT.md` (## Scored baseline (S18)); driver `eval/qa/run_s18_scoring.sh`,
analysis `eval/qa/s18_report_stats.py`.
- **Headline split by answer family** (pooled, n≥15 so none suppressed): single-pass combined
  number/date 0.545 (n=124) · short-categorical 0.545 (n=153) · long-free-text 0.469 (n=208).
  **Long-free-text exact-match is 0.11 vs soft token-F1 0.40** — exact-match is low by design;
  soft F1 is the fair read for paragraphs. Agentic lifts all three (long-free-text 0.554).
- **"Low source-F1 = over-citation" is WRONG here — corrected from the data.** Source **precision
  is high (0.82–0.96)**, **recall is the binding metric (0.45–0.76)**. By `eval/metrics.prf1` a
  no-citation item scores `(P=1.0, R=0.0)`, so high mean precision is **inflated by refusals**; the
  F1 gap is a **recall/under-citation (refusal)** shortfall. Among *citing* items P≈R≈F1 (0.75–0.94,
  multi-cite ≤21%) → essentially no over-citation. Always decompose no-cite-rate vs among-citing P/R
  before calling low F1 "over-citation".
- **Agentic uniformly > single-pass on combined reward** (e.g. entity 0.54→0.76, legal_clause
  0.37→0.57), almost entirely by cutting the insufficient-context refusal rate (legal_clause
  0.52→0.10) → recall up. Real legal/financial free-text (legal_clause floor 0.37) scores below the
  synthetic set, as expected — honest, not a regression.
- **Methodology locked for this corpus:** per-dataset bootstrap CIs on answer/recall/F1/combined
  (10k resamples, reconciles with score.py's 2k `combined_reward_ci95`); family split by gold token
  count (number/date verbatim-exact · short-cat ≤4 tok · long-free ≥5 tok); **no cross-corpus
  significance vs the 150-item synthetic set** (unpaired + confounded). Anchor-leak makes retrieval
  trivial → O11 scoped to "gold non-circular", NOT retrieval realism (use O12/S20 for lift).

## Open questions
- **NEW (O12/S20):** grow the key-free `RANKING_QUERY_IDS` set toward ~25–30 *discriminating* queries to
  pull the win-rate MDE down to ~0.7 (below that only sweeps are detectable). Channel-isolated entry has the
  design.
- **NEW (O13/S19):** run the `reward.py` extraction-bias audit (typed-field fill-rate + FN-rate grid per
  local model) and confirm extractor-invariance of the answerer ranking before publishing a "best answerer".
- S8 aggregation: simple mean-of-balanced-accuracy vs TabArena normalized score — likely report **both**
  (raw spread + normalized table). [Partly resolved S10.3: report de-mixed binary/multiclass + adjusted
  balanced accuracy as the cross-task aggregate; normalized-score table still optional.]
- **RESOLVED (S10.3):** CD-diagram tie handling — implemented a hand-rolled Demšar CD (scipy+matplotlib;
  `scikit_posthocs`/`autorank` not installed offline). Wilcoxon-Holm is stricter than the Nemenyi bar on our
  suite; report Wilcoxon-Holm as the verdict, CD as visual only.
- **RESOLVED (S10.3):** S9 is **not strictly monotone** (real 8.09M dip), but smallest→largest is significant;
  seed noise is tiny, between-dataset variance is large → no fittable exponent, paired tests only.
- **RESOLVED (S10.3):** `track_run()` accepts param/tag/metric dicts; used **Pattern A** (one run per config +
  summary) for S5. Pattern B (nested) still untried — not needed for these summaries.
- **RESOLVED (S10.3):** S5 paired-bootstrap CIs computed — all include 0, "washes out" confirmed.
- New gap: persist `predict_proba` in the spread/size harness so a **proper scoring rule (log-loss/Brier)** can
  be reported next run; and join training-run CE (in `tabcl-train`/`tabcl-size-sweep`) for an S9 CE-vs-params panel.

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
| 2026-06-23 | Eval methodology for tabular FMs & retrieval (metrics, significance, TabArena/TALENT, spread, bootstrap CIs) | entries/tabular-fm-eval-methodology--2026-06-23.md | high |
| 2026-06-23 | Model-size scaling at tiny scale + reproducible MLflow logging schema | entries/scaling-analysis-small-scale-mlflow--2026-06-23.md | medium |
| 2026-06-23 | S10.3 statistical backbone — applied S5/S8/S9 CIs + paired significance results & methodology decisions | entries/s10-3-significance-backbone--2026-06-23.md | high |
| 2026-06-25 | Channel-isolated, LLM-free retrieval-lift A/B (recall@k/nDCG@k ON−OFF); key-free multi-row queries break the anchor-leak circularity; paired bootstrap + randomization + win-rate MDE; pre-register the O4 null | entries/channel-isolated-retrieval-lift-eval--2026-06-25.md | high |
| 2026-06-25 | Paired panel stats: McNemar (exact/χ²) for binary correctness vs Wilcoxon for continuous reward, block-by-dataset + CMH; reward.py extraction-bias audit (fill-rate + FN-rate grid) before any "best answerer" claim | entries/paired-panel-stats-mcnemar-reward-bias--2026-06-25.md | high |
