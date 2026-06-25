---
topic: Channel-isolated LLM-free retrieval-lift evaluation (recall@k / nDCG@k ON−OFF) for the TabICL channel
agent: evaluation-expert
date: 2026-06-25
sources:
  - "Smucker, Allan, Carterette 2007, CIKM — A comparison of statistical significance tests for IR evaluation: https://dl.acm.org/doi/10.1145/1321440.1321528"
  - "Urbano, Nagler 2019 (score-distribution sig-test comparison, IR): https://arxiv.org/pdf/1901.10696"
  - file: eval/run_eval.py
  - file: eval/metrics.py
  - file: eval/queries.py
  - file: eval/qa/mine.py
  - file: experts/evaluation/entries/s10-3-significance-backbone--2026-06-23.md
  - "Project locked finding O4 / S5: experts/evaluation/knowledge.md (no detectable TabICL-channel lift; OFF by default)"
confidence: high
---
# Channel-isolated, LLM-free retrieval-lift evaluation (recall@k / nDCG@k ON−OFF)

Scoped question: how do we measure whether the TabICL row-embedding **retrieval channel** adds
anything, with real statistical power, when the mined QA sets' verbatim unique-key anchor makes
retrieval null-by-construction? Unblocks O12 / stage S20. Builds on `s10-3-significance-backbone`
(paired bootstrap + sign test for the S5 A/B) — that entry holds the applied S5 numbers; this one
is the *design* for a clean, channel-isolated, key-free A/B.

## Key take-aways
- **The A/B already exists — reuse it, don't rebuild.** `eval/run_eval.py` parses each query ONCE
  (regex, deterministic) and varies ONLY the retrieval kwargs across configs, so `iv_hybrid_tabicl`
  (`use_tabicl=True`) vs `iii_hybrid` (`use_tabicl=False`) is *exactly* the channel-isolated ON−OFF
  contrast (same parse, same candidate pool, same fusion); `vi_full` vs `v_hybrid_rerank` is the same
  contrast with the reranker on. DV = per-query `recall@{5,10}` / `nDCG@{5,10}` / `P@{5,10}` / `MRR@10`
  from `eval/metrics.py`. **No LLM/chatbot in the loop** — the QA reward is LLM-confounded and
  retrieval-insensitive, so end-to-end reward cannot attribute a delta to the channel.
- **Why the mined QA sets are unusable for retrieval lift (the circularity).** `eval/qa/mine.py`
  anchors every mined question on the row's *minimal unique identifier* and "requires the model to
  embed that phrase verbatim" (`_pick_anchor`, prompt L217-219, `_row_unique_by` L147). A verbatim
  unique key means FTS/BM25 resolves the gold row trivially → recall@k ≈ 1.0 and `nDCG@k` ≈ 1.0 for
  *every* config → the channel cannot be discriminated. Retrieval lift is **null-by-construction** on
  any key-anchored query. This is the standing "RAG-eval circularity" deviation; do not measure lift
  on `eval/qa/datasets/*.jsonl`.
- **Key-free, paraphrased, multi-row query design breaks the anchor leak.** `eval/queries.py`'s
  `q31-q42` (`RANKING_QUERY_IDS`) are the right template: programmatic GT, but written so the regex
  parser extracts **no isolating filter** and the query targets **multiple same-table rows**, so
  dense/FTS/TabICL *ranking* is the deciding factor. A query must (a) contain **no verbatim unique
  key**, (b) be paraphrased away from the row's literal field strings, and (c) have **|GT| ≥ 2 in the
  same table** so the channel has to discriminate *within* a table — exactly where TabICL embeddings
  could in principle help. A single-row target makes every reasonable channel tie at recall@k.
- **nDCG@k / P@k are primary; recall@k is conditional.** Many GT sets have |GT| ≫ k, so recall@k is
  capped at k/|GT| and is small by construction (`run_eval.py` note L254-257). Use **nDCG@k and P@k**
  as the headline ranking quality; report **recall@k only on the small-|GT| subset** where it is
  meaningful. The ON−OFF DV the prompt names ("recall@k") should in practice be read on nDCG@k for the
  many-row queries and recall@k for the small-|GT| ones.
- **Pre-register the O4 null.** The locked project finding is "no detectable TabICL-channel lift → OFF
  by default." On the grown 42-query set the channel is a **small but statistically detectable NEGATIVE**
  on P@10/nDCG@10 (CIs exclude 0) and **indistinguishable from 0** on the discriminating subset (see
  `knowledge.md` S5 42-query block). So the **pre-registered prediction is a flat/slightly-negative
  ON−OFF curve** — that is the honest expected result, not a surprise to be explained away.
- **Statistics: paired bootstrap CI + randomization p, reported against the noise floor + an MDE.**
  Smucker et al. 2007 (TREC AP runs): the **randomization (permutation) test and the bootstrap are
  near-equivalent to the paired t-test**; the **sign and Wilcoxon tests are more conservative / lower
  power**. So for the ON−OFF Δ on per-query nDCG@k: percentile **paired bootstrap over queries** for the
  95% CI, **paired randomization (sign-flip) test** for the p-value, and a **sign-test win-rate** as the
  robust sanity check. Always pair the verdict with a **minimum detectable effect (MDE)**.
- **Win-rate MDE (why a null here is "underpowered", not "proven zero").** Two-sided sign test, α=0.05,
  power 0.80, over n non-tied query pairs: detectable win-rate ≥ **0.87 (≈10/12) at n=12**, ≥ **0.71
  (≈30/42) at n=42**, ≥ 0.70 at n=50, ≥ 0.65 at n=100. So the n=12 discriminating subset can only catch
  a near-total sweep; the channel would have to win ~10/12 queries to register. Report this with every
  null so it reads as "we cannot detect effects smaller than X," consistent with the IR ~50-topic power
  floor (`knowledge.md` RAG-eval line) and the s10-3 wide-CI framing.

## Pseudo-code
```python
# Channel-isolated ON-OFF lift on a KEY-FREE, multi-row query set (no LLM in the loop).
# Reuse eval/run_eval.run(): parse-once, vary only use_tabicl. ON=iv_hybrid_tabicl, OFF=iii_hybrid.
import numpy as np
from eval.run_eval import run            # existing harness
from eval.queries import RANKING_QUERY_IDS

out = run(query_ids=RANKING_QUERY_IDS,   # key-free, multi-row, ranking-discriminating ONLY
          configs=["iii_hybrid", "iv_hybrid_tabicl"], do_rerank=False)
qids = [q["id"] for q in out["queries"]]
METRIC = "ndcg@10"                        # primary; also loop precision@10, mrr@10; recall@10 on small-|GT|

on  = np.array([out["per_query"]["iv_hybrid_tabicl"][q]["metrics"][METRIC] for q in qids])
off = np.array([out["per_query"]["iii_hybrid"][q]["metrics"][METRIC] for q in qids])
d   = on - off                            # paired per-query deltas

# (1) paired BOOTSTRAP over queries -> 95% CI on mean(ON-OFF)
rng = np.random.default_rng(0); B = 10_000; n = len(d)
boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
ci = np.percentile(boot, [2.5, 97.5])

# (2) paired RANDOMIZATION (sign-flip) test -> two-sided p  (Smucker et al. 2007)
obs = abs(d.mean())
signs = rng.choice([-1, 1], size=(B, n))
perm = np.abs((signs * d).mean(axis=1))
p_rand = (perm >= obs - 1e-12).mean()

# (3) win-rate + MDE so a null is honest about power
wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
ties = n - wins - losses                  # report ties explicitly (channel reshuffles but ties on metric)

# pre-registered MDE: smallest win-rate a two-sided sign test can catch at this n (alpha .05, power .80)
from scipy import stats
def sign_mde(m, a=0.05, pw=0.80):
    lo, hi = stats.binom.ppf(a/2, m, .5), stats.binom.ppf(1-a/2, m, .5)
    for p in np.linspace(.5, 1, 501):
        if stats.binom.cdf(lo-1, m, p) + (1 - stats.binom.cdf(hi, m, p)) >= pw: return p
mde = sign_mde(wins + losses)             # non-tied pairs only

print(f"{METRIC} ON-OFF Δ={d.mean():+.3f}  CI[{ci[0]:+.3f},{ci[1]:+.3f}]  p_rand={p_rand:.3f}  "
      f"wins {wins}/{losses} (ties {ties})  MDE win-rate≥{mde:.2f}")
# VERDICT RULE: if CI includes 0 AND |Δ| < bootstrap half-width AND win-rate < MDE -> "no detectable lift,
# underpowered below MDE", NOT "no effect". (Cite s10-3: paired test is the verdict, not unpaired CIs.)
```

## Best practice
- **Channel-isolated, parse-once.** Vary only `use_tabicl`; keep the regex parse, candidate pool
  (`CANDIDATE_K=50`) and fusion identical — `run_eval.py` already guarantees this. Never re-parse per
  config (that confounds the channel with parsing).
- **Key-free multi-row query set.** Use / extend `RANKING_QUERY_IDS`; GT stays programmatic from the
  canonicalized corpus (`eval/queries.py`). Add queries until n ≥ ~25–30 *discriminating* queries to
  lift the win-rate MDE toward ~0.7 (below that, only sweeps are detectable).
- **No LLM in the retrieval A/B.** Score `row_uid` rankings directly against programmatic GT. Keep the
  chatbot/reward path entirely out — it cannot isolate the channel.
- **Report the full quartet:** ON−OFF Δ + paired-bootstrap 95% CI + randomization p + win/loss/tie
  counts, *and* the pre-registered MDE and the seed/resample noise floor. Compare |Δ| to the noise
  floor; a Δ smaller than the noise is a wash (s10-3 methodology decision #2 / #7).
- **De-mix by query type if you aggregate** (small-|GT| recall@k vs many-row nDCG@k have different
  ceilings — don't average them into one headline; cf. s10-3 de-mix decision #4).
- **MLflow:** log via the S5 Pattern-A path (`eval/log_metrics_mlflow.py`, experiment `tabcl-rag-eval`):
  one run per config + a summary run carrying ON−OFF Δ/CI/p/MDE; idempotent on run name.

## Expectations
- **Pre-registered prediction (O4):** ON−OFF curve is **flat or slightly negative**. On the full 42 the
  channel is a tiny detectable negative on P@10/nDCG@10 (CI excludes 0); on the discriminating subset it
  is indistinguishable from 0. A flat/negative result **confirms** the OFF-by-default lock-in; it is not
  a failed experiment.
- **CIs are wide by construction** at n≤42 (paired-bootstrap half-width ≈ ±0.09 at per-query sd 0.30,
  n=42; ≈ ±0.17 at n=12). Only large effects are detectable; the channel reshuffles top-10 on ~all
  queries yet the aggregate barely moves (`run_eval.py` overlap diagnostic).
- A checkpoint/size sweep of the same A/B is expected to be a **flat curve** — pre-register that too, so
  a flat size→lift relationship is read as the honest null, not noise hunting.

## DO / DON'T
- **DO** measure lift on a **key-free, paraphrased, multi-row** query set (`RANKING_QUERY_IDS` template);
  GT programmatic.
- **DO** use the existing parse-once `run_eval.py` ON−OFF (`iv` vs `iii`, `vi` vs `v`); nDCG@k/P@k primary,
  recall@k only on small-|GT|.
- **DO** report Δ + paired-bootstrap CI + randomization p + win/loss/tie + a pre-registered **MDE**, and
  compare to the noise floor.
- **DO** pre-register the O4 null (flat/slightly-negative) before running.
- **DON'T** measure retrieval lift on the **mined QA sets** — the verbatim unique-key anchor makes
  recall null-by-construction (`eval/qa/mine.py`).
- **DON'T** put the chatbot / `reward.py` in the retrieval A/B (LLM-confounded, retrieval-insensitive).
- **DON'T** claim "no effect" without the MDE; a null at n=12 only rules out a ~10/12 sweep.
- **DON'T** read overlapping *unpaired* CIs as the verdict — the **paired** test is the verdict
  (s10-3 decision #2).
- **DON'T** average small-|GT| recall@k with many-row nDCG@k into one headline.

## References
- Smucker, Allan, Carterette, *A comparison of statistical significance tests for information retrieval
  evaluation*, CIKM 2007 — randomization & bootstrap ≈ paired t-test; sign/Wilcoxon more conservative.
  https://dl.acm.org/doi/10.1145/1321440.1321528
- Urbano & Nagler, *Using Score Distributions to Compare Statistical Significance Tests for IR
  Evaluation*, 2019 — corroborates randomization/bootstrap as the IR-standard paired tests.
  https://arxiv.org/pdf/1901.10696
- `eval/run_eval.py` — parse-once channel-isolated ablation harness (configs `iii`/`iv`/`v`/`vi`,
  overlap diagnostics, locked OFF-by-default conclusion).
- `eval/metrics.py` — binary-relevance P@k / recall@k / nDCG@k / MRR.
- `eval/queries.py` — programmatic-GT query set; `RANKING_QUERY_IDS` (key-free, multi-row).
- `eval/qa/mine.py` — verbatim-unique-key anchoring (`_pick_anchor`, `_row_unique_by`) = the
  null-by-construction circularity for retrieval lift.
- `experts/evaluation/entries/s10-3-significance-backbone--2026-06-23.md` — applied S5 paired-bootstrap +
  sign-test results; paired-vs-unpaired-CI methodology.
- `experts/evaluation/knowledge.md` — locked O4/S5 null (no detectable lift; OFF by default; 42-query
  detectable-negative update).
