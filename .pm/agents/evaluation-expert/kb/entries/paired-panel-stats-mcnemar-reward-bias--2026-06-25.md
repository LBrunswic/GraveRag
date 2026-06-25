---
topic: Paired statistics for a multi-model answerer panel (McNemar) + reward extraction-bias audit
agent: evaluation-expert
date: 2026-06-25
sources:
  - "McNemar 1947, Psychometrika 12(2):153-157 — note on the sampling error of the difference between correlated proportions"
  - "Dietterich 1998, Neural Computation 10(7):1895-1923 — Approximate statistical tests for comparing supervised classification learning algorithms: https://direct.mit.edu/neco/article/10/7/1895/6224"
  - "Demšar 2006, JMLR — Statistical comparisons of classifiers over multiple data sets: https://jmlr.org/papers/v7/demsar06a.html"
  - "Benavoli et al. 2016, JMLR — Should we really use post-hoc tests based on mean-ranks? https://jmlr.org/papers/v17/benavoli16a.html"
  - file: eval/qa/reward.py
  - file: experts/evaluation/entries/s10-3-significance-backbone--2026-06-23.md
confidence: high
---
# Paired panel statistics (McNemar) + reward extraction-bias audit

Scoped question: what paired tests compare ≥3 local chat-LLM answerers on the same QA items across
datasets, and how do we audit `eval/qa/reward.py` value-extraction for cross-model bias **before** any
"best answerer" claim? Unblocks O13 / stage S19. The panel-level omnibus + post-hoc machinery is
already held in `s10-3-significance-backbone` (Friedman + Wilcoxon-Holm + Nemenyi-CD) — this entry
**fills the gaps**: the paired test for *binary* correctness (McNemar) and the extraction-bias audit.

## Key take-aways
- **The panel test is already decided — cite, don't re-derive.** For ≥3 answerers over per-dataset
  scores: **Friedman omnibus**, make the *claims* with **pairwise Wilcoxon + Holm** (Benavoli 2016: the
  Nemenyi mean-ranks verdict flips when the model pool changes), **Nemenyi-CD as the visual only**. All
  applied/empirically-confirmed in `s10-3-significance-backbone` (S9: Nemenyi tied 3 models while
  Wilcoxon-Holm separated all 6). Reuse `tabicl_repro/compute_significance.py`'s hand-rolled
  Friedman/Wilcoxon-Holm/CD (offline; `scikit_posthocs`/`autorank` not installed).
- **The GAP: McNemar's test for paired BINARY correctness.** `reward.py` emits **`answer_correct ∈ {0,1}`**
  per item (and `grounded_correct`, `is_refusal`). To compare answerer A vs B on the same items, build the
  2×2 discordant table on those binary flags: **b = items A-correct / B-wrong**, **c = A-wrong / B-correct**;
  the concordant cells (both right, both wrong) **carry no information**. Under H0, **b ~ Binomial(b+c, 0.5)**.
  Use the **exact binomial test** when discordant count b+c is small (< ~25 — likely per dataset with local
  models); use the χ² form with **Edwards continuity correction χ²=(|b−c|−1)²/(b+c)** (1 dof) when b+c is
  large. This is Dietterich's (1998) recommended paired test when models are fit once and re-fitting is
  impractical — exactly the chat-answerer setting.
- **McNemar vs Wilcoxon — they answer different questions; pick by data type.** **McNemar = paired
  BINARY** (use on `answer_correct` / `grounded_correct` / refusal-correct, the thresholded outcome).
  **Wilcoxon signed-rank = paired CONTINUOUS** (use on `combined_reward`, `answer_score`, `source_f1` — the
  graded F1/score). `reward.py` produces both, so a paper that quotes both an accuracy and a mean-reward
  headline needs **both** tests. Do **not** McNemar a continuous score or Wilcoxon a 0/1 flag.
- **Block by dataset — never pool all items into one McNemar table.** Datasets differ wildly in
  difficulty and item count; pooling invites a Simpson/confounding artifact. Two clean designs: (a) **per
  dataset** McNemar, then combine across datasets with a **stratified McNemar = Cochran–Mantel–Haenszel**
  (strata = dataset); or (b) **aggregate to per-dataset accuracy** and run paired **Wilcoxon over
  datasets** (the Demšar block design, the s10-3 default, unit-of-analysis = per-dataset score, N=#datasets
  not #items — s10-3 decision #1). For the ≥3-model headline, design (b) feeds straight into
  Friedman+Wilcoxon-Holm.
- **`reward.py` extraction is surface-form-sensitive — audit it BEFORE ranking.** `extract_prediction()`
  pulls the typed value, falling back to **hand-tuned regexes**: `_BOOL_POS_RE`/`_BOOL_NEG_RE`
  (positional, first-cue-wins, L46-51/166-186), `_NUM_IN_TEXT_RE` takes the **FIRST number in prose**
  (L39/195-196), `_ISO_RE` for dates, list = split on `[,\n;]`. These are tuned to one phrasing. A model
  that answers **"Affirmative"/"Correct"** misses `_BOOL_POS_RE` → `None` → scored wrong; **"Per the 2024
  filing, the fee is 1.25%"** → first number = 2024 → wrong; **"55 million"** → regex grabs `55`,
  magnitude lost. Because `CORRECT_BAR` for number/date/bool/list/table is **0.999** (L33-36), an
  **extraction miss is indistinguishable from a wrong answer** in `answer_correct` — so a phrasing-unlucky
  model is penalized at extraction, not at competence. That biases any "best answerer" ranking.
- **The real bias lever is the typed-field FILL RATE.** `extract_prediction` **prefers** the constrained-
  decoding fields `value_number`/`value_date`/`value_bool`/`value_list`/`value_table` and only falls back
  to the brittle regex when they are null (L189-213). So a model that reliably populates `value_number` is
  graded cleanly; a model that leaves it null and answers in prose is at the mercy of the fallback. **Audit
  the per-model typed-field fill-rate first** — a low score that is really a low fill-rate is an extraction
  artifact, not a competence gap.
- **Concrete audit (hold gold fixed, vary surface form).** Build an **extraction unit-test grid**: per
  `answer_type`, take a *known-correct* value and render it in K surface forms spanning each model's style
  (digits vs words; `$55,000,000` vs `55 million` vs `55M`; `Affirmative`/`Negative`/`Correct` vs
  `Yes`/`No`; hedged prose; a leading context-number; ISO date vs `March 3, 2024`). Run each through
  `extract_prediction()` + the matching scorer with **gold = the true value**, measure the
  **false-negative rate** (correct answer scored 0 by extraction). **Bias = FN-rate delta across surface
  forms / across the models' characteristic styles.** A χ²/McNemar on (style × extraction-success) over
  the grid quantifies unfairness. Also tabulate **typed-field fill-rate per model** on the real run.

## Pseudo-code
```python
import numpy as np
from scipy import stats

# ---- McNemar on paired binary correctness (A vs B on the SAME items, one dataset stratum) ----
def mcnemar(correct_a, correct_b):           # arrays of {0,1} aligned by item
    a, b_ = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b = int((a & ~b_).sum())                 # A right, B wrong
    c = int((~a & b_).sum())                 # A wrong, B right  (concordant cells ignored)
    m = b + c
    if m == 0: return dict(b=0, c=0, p=1.0, test="degenerate")
    if m < 25:                               # exact binomial (small discordant -> local-model norm)
        p = stats.binomtest(min(b, c), m, 0.5, alternative="two-sided").pvalue
        return dict(b=b, c=c, m=m, p=p, test="exact")
    chi2 = (abs(b - c) - 1)**2 / m           # Edwards continuity correction, 1 dof
    return dict(b=b, c=c, m=m, p=stats.chi2.sf(chi2, 1), test="chi2_cc")

# ---- stratify across datasets: per-dataset McNemar, combine via Cochran-Mantel-Haenszel ----
def cmh(strata):                              # strata = list of (b, c) per dataset
    num = sum(b - c for b, c in strata)       # CMH for matched pairs = sum(b-c) over strata
    den = sum(b + c for b, c in strata)
    chi2 = num**2 / den if den else 0.0
    return dict(chi2=chi2, p=stats.chi2.sf(chi2, 1), n_disc=den)

# Panel of >=3 models -> aggregate to per-dataset accuracy, then Friedman + Wilcoxon-Holm + Nemenyi-CD
#   (already implemented offline in tabicl_repro/compute_significance.py; cite s10-3, do not re-derive).

# ---- extraction-bias audit: hold gold fixed, vary surface form, measure FN rate ----
from eval.qa.reward import extract_prediction, score_number, score_bool, score_date
GRID = {  # known-correct value -> surface forms spanning model styles
  "number": (55_000_000, ["$55,000,000", "55000000", "55 million", "USD 55M",
                          "Per the 2024 filing, 55,000,000", "fifty-five million"]),
  "bool":   (True,       ["Yes", "True", "Affirmative", "Correct", "It is in place",
                          "Indeed, this applies"]),
  "date":   ("2024-03-03", ["2024-03-03", "March 3, 2024", "03/03/2024", "3 Mar 2024"]),
}
def fn_rate(atype, gold, forms):              # fraction of CORRECT answers scored 0 by extraction
    misses = 0
    for s in forms:
        pred = extract_prediction({"answer_text": s, "value_number": None,
                                   "value_date": None, "value_list": None}, atype)
        sc = {"number": lambda: score_number(pred, gold),
              "bool":   lambda: score_bool(pred, gold),
              "date":   lambda: score_date(pred, gold)}[atype]()
        misses += (sc < 0.999)
    return misses / len(forms)
# Bias verdict: if fn_rate differs across a model's characteristic forms -> fix extraction first.
```
Reference MDEs (two-sided, α=0.05, power 0.80): McNemar exact needs a discordant split of ≈ **9/1 at
m=10**, **16/4 at m=20**, **22/8 at m=30**, **35/15 at m=50** — so with few discordant items per
dataset the test only catches large asymmetries; report this rather than implying a tie is proven.

## Best practice
- **Choose the test by data type:** McNemar (exact when discordant <25) on `answer_correct`/
  `grounded_correct`; Wilcoxon signed-rank on `combined_reward`/`answer_score`/`source_f1`; Friedman +
  Wilcoxon-Holm (CD as visual) for the ≥3-model panel (cite s10-3).
- **Block by dataset**: per-dataset McNemar + CMH for the binary headline, or per-dataset accuracy +
  Wilcoxon-over-datasets for the Demšar design. Unit of analysis = per-dataset score, not per-item
  (s10-3 #1) when aggregating the panel.
- **Audit extraction before ranking:** report **per-model typed-field fill-rate** and the extraction-grid
  **FN-rate** alongside accuracy; a low score that is really an extraction/fill-rate artifact must be
  visible.
- **Sensitivity-check the ranking against the extractor:** re-grade with a widened/model-agnostic extractor
  (broaden bool lexicon `affirmative/negative/correct/incorrect`; for numbers prefer `value_number` and,
  on fallback, normalize magnitude words and skip leading year/context numbers) and confirm the model
  *order* is invariant. Only then make a "best answerer" claim.
- **Report MDE / power** with every non-significant pair (discordant counts will be small with local
  models).

## Expectations
- Per-dataset discordant counts will often be **small** → McNemar **underpowered** → use the exact
  binomial and report the MDE; an honest "no significant difference, but only a ≥X asymmetry was
  detectable" beats a false tie.
- Extraction bias is **plausible and must be ruled out, not assumed away**: the bool cue-lexicon and
  first-number heuristic are the most likely offenders; the typed-field fallback means fill-rate disparity
  is the dominant confound. A "best answerer" claim is **invalid** until fill-rate parity (or its
  accounting) and extractor-sensitivity invariance are shown.
- After the audit, expect the ranking to **mostly survive** but with at least one model's gap shrinking
  once extraction is fair — report the before/after as part of the honesty stance.

## DO / DON'T
- **DO** use McNemar (exact for small discordant) on binary correctness, Wilcoxon on continuous reward,
  Friedman+Wilcoxon-Holm for the panel (cite s10-3).
- **DO** block by dataset (per-dataset McNemar + CMH, or per-dataset accuracy + Wilcoxon-over-datasets).
- **DO** audit `reward.py` extraction first: report typed-field fill-rate + extraction-grid FN-rate per
  model, and sensitivity-check the ranking against a widened extractor.
- **DON'T** pool all items across datasets into one McNemar table (Simpson/confounding).
- **DON'T** count concordant pairs, McNemar a continuous score, or Wilcoxon a 0/1 flag.
- **DON'T** treat an extraction miss as a wrong answer — `CORRECT_BAR≈0.999` makes them
  indistinguishable; separate competence from extraction.
- **DON'T** rank answerers before the extraction-bias audit, and **DON'T** claim a tie without the
  discordant-count MDE.

## References
- McNemar, *Note on the sampling error of the difference between correlated proportions or percentages*,
  Psychometrika 12(2):153-157, 1947 — the paired-binary test on the discordant cells.
- Dietterich, *Approximate statistical tests for comparing supervised classification learning algorithms*,
  Neural Computation 10(7):1895-1923, 1998 — recommends McNemar when models are fit once; defines the
  continuity-corrected χ² form. https://direct.mit.edu/neco/article/10/7/1895/6224
- Demšar, *Statistical comparisons of classifiers over multiple data sets*, JMLR 7, 2006 — Friedman +
  block design over datasets. https://jmlr.org/papers/v7/demsar06a.html
- Benavoli et al., *Should we really use post-hoc tests based on mean-ranks?*, JMLR 17, 2016 —
  Wilcoxon-Holm over Nemenyi mean-ranks for verdicts. https://jmlr.org/papers/v17/benavoli16a.html
- `eval/qa/reward.py` — typed scorers, `extract_prediction`, `_BOOL_POS_RE`/`_BOOL_NEG_RE`,
  `_NUM_IN_TEXT_RE`, `CORRECT_BAR`, `answer_correct`/`grounded_correct` (the audit target).
- `experts/evaluation/entries/s10-3-significance-backbone--2026-06-23.md` — panel omnibus/post-hoc
  backbone, unit-of-analysis decision, offline Friedman/Wilcoxon-Holm/CD implementation.
