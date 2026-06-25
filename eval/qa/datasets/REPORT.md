# Mined QA datasets — validation report

Five per-dataset QA-query-answer sets, agentic-mined from the real datasets onboarded onto
the TabCL corpus on **2026-06-25**. One `.jsonl` per dataset, same `QAItem` schema as the
synthetic benchmark (`eval/qa/dataset.jsonl`).

## How they were built (gold is never the LLM's)

`eval/qa/mine.py` + `scripts/mine_new_qa.sh`, using the local **`llama3:latest` (8B)** on
node1's GPU. Per family:

1. **Propose** — the LLM reads one row and proposes natural questions, choosing which
   field is the answer and how to phrase it (trader/lawyer register, slang allowed).
2. **Anchor (harness-owned)** — the harness picks the row's *minimal unique identifier*
   (a readable name where possible, else an id, else a field-pair) and requires the model
   to embed that phrase verbatim, so each question resolves to exactly one row.
3. **Verify (corpus-derived gold)** — the answer is read straight from the canonical
   `fields[answer_field]`, typed (number/date/bool/text), rejected if it leaks into the
   question, the anchor is missing, the field is constant across the family, or the answer
   is unparseable. Only survivors become `QAItem`s.
4. **Ground** — `eval/qa/add_source_extracts.py` attaches the exact LanceDB `text` for each
   gold source row.
5. **`--verify`** — re-extract every gold from its row and re-check `corpus_hash`.

So the LLM only ever *phrases*; every `gold_answer` is computed and re-verified from the data.

## Datasets

| Dataset (`eval/qa/datasets/`) | Family | Source / License | Items | Answer types | Verify |
|---|---|---|---|---|---|
| `fund_fee.jsonl` | fund_fee | SEC Mutual-Fund Risk/Return · public domain | 100 | number 99, text 1 | ✅ 100/100 |
| `entity.jsonl` | entity | GLEIF LEI Golden Copy · CC0 | 100 | text 75, date 24, number 1 | ✅ 100/100 |
| `legal_clause.jsonl` | legal_clause | CUAD · CC BY 4.0 (Atticus) | 100 | text 100 | ✅ 100/100 |
| `deal_point.jsonl` | deal_point | MAUD · CC BY 4.0 (Atticus) | 97 | text 76, bool 21 | ✅ 97/97 |
| `glossary.jsonl` | glossary | CFTC Glossary + slang map · PD/CC0 | 88 | text 88 | ✅ 88/88 |
| **Total** | — | — | **485** | number 100, text 360, date 24, bool 21 | **✅ 485/485** |

### Answer fields exercised (question variety)
- **fund_fee** — expense_ratio 36, management_fee 24, expense_example_1yr 20, distribution_12b1_fee 9, net_expense_ratio 8, fee_waiver 2, fund_id 1
- **entity** — entity_status 28, headquarters_country 27, registration_date 23, registration_status 8, jurisdiction 6, legal_form 4, lei 3, next_renewal_date 1
- **legal_clause** — governing_law 38, clause_text 31, contract_id 24, clause_category 7
- **deal_point** — clause_text 49, answer 41, deal_point 7
- **glossary** — definition 84, register 4

## Verification summary

- **Gold re-verified from rows:** 485 / 485 (100%) — every `gold_answer` re-extracted from
  its source row matches, within `tolerance`.
- **Source resolution:** 485 / 485 gold source uids resolve in the LanceDB index
  (`add_source_extracts` reported 0 unresolved for every dataset); every item carries its
  `gold_source_extract`.
- **Corpus consistency:** all items share one `corpus_hash = 321f6e7cce6b9303`
  (corpus = synthetic + EDGAR + the 5 new families; index rebuilt on node1, 9 953 rows).
- The constant field `source` ("CFTC Glossary") was auto-excluded as an answer in glossary.

## Reproduce

```bash
# 1. fetch the 5 datasets (one script each)
python scripts/fetch_fund_fee.py      --out data/fund_fee
python scripts/fetch_gleif.py         --out data/gleif
python scripts/fetch_cuad.py          --out data/cuad
python scripts/fetch_maud.py          --out data/maud
python scripts/fetch_cftc_glossary.py --out data/glossary
# 2. rebuild the index (GPU host), then mine + ground + verify all five
python -m rag.build_index --data data --db rag/index/tabcl_lancedb
MAXROWS=90 K=3 N=100 bash scripts/mine_new_qa.sh
# re-verify any single dataset against the corpus:
python -m eval.qa.mine --verify --out eval/qa/datasets/fund_fee.jsonl
```

## Notes / limitations

- **v1 scope** is single-row `lookup` + `free_text` questions — covers all five datasets.
  List / table / multi-hop mining is a documented follow-up.
- Phrasing is LLM-generated, so occasional questions read slightly awkwardly (e.g. an
  entity question asks "what year" while the gold is the full ISO date). The **gold is
  always correct by construction**; only wording varies.
- `fund_fee` anchors sometimes use the opaque SEC `fund_id` (no human-readable share-class
  names exist in the source), so a few questions embed a long identifier.
- These sets are **not** merged into the 150-item synthetic benchmark; they are independent
  per-dataset evaluation sets (one file each), per the chosen layout.

## Scored baseline (S18)

The five mined sets were scored end-to-end with the programmatic typed reward
(`eval/qa/reward.py`: `combined = 0.6·answer_score + 0.4·source_F1`) and logged to MLflow.

**Setup.** Model `llama3:latest` (8B) on node1 (RTX 4090 24 GB). Backend = `gen-local`
(retrieve via the live `/retrieve` over the **rebuilt 9 953-row index**, generate locally with
the current `rag/chat` code). `k=8`, reranker **ON**, **TabICL retrieval channel OFF** (the
production default, per the locked O4/S5 "no detectable lift" finding). Long-free-text sets
(`legal_clause`, `deal_point`, `glossary`) used `TABCL_CHAT_NUM_PREDICT=1024` so long clause /
definition golds are not truncated; `fund_fee`/`entity` used the 512 default. Two passes per
dataset: **single-pass** (the headline) and **agentic** (`--backend agent --max-iters 3`).
All items carry `corpus_hash = 321f6e7cce6b9303` (matches the rebuilt index + the gold files).

**Provenance.** MLflow experiment `tabcl-qa-eval` (node1, `http://127.0.0.1:5000`), 10 FINISHED
runs `qa-eval--llama3_8b--{singlepass,agentic}--{fund_fee,entity,legal_clause,deal_point,glossary}`;
result dirs `eval/qa/results/s18/<ds>__<mode>/{summary.json,predictions.jsonl}`. Per-dataset
point estimates reconcile exactly with each run's MLflow metrics. CIs are **percentile bootstrap**
(10 000 resamples, seed 42, over the per-item scores in `predictions.jsonl`); the `combined` CI
reconciles with `summary.json:combined_reward_ci95` (score.py's 2 000-resample bootstrap). The
scoring driver is `eval/qa/run_s18_scoring.sh`.

### Per-dataset — single-pass (headline)

| Dataset | n | answer-score [95% CI] | source-recall [95% CI] | source-prec. | source-F1 [95% CI] | combined [95% CI] |
|---|---|---|---|---|---|---|
| fund_fee     | 100 | 0.530 [0.430, 0.630] | 0.470 [0.370, 0.570] | 0.89 | 0.470 [0.370, 0.570] | 0.506 [0.416, 0.596] |
| entity       | 100 | 0.498 [0.403, 0.595] | 0.590 [0.490, 0.690] | 0.96 | 0.590 [0.490, 0.690] | 0.535 [0.444, 0.624] |
| legal_clause | 100 | 0.336 [0.255, 0.419] | 0.450 [0.350, 0.550] | 0.92 | 0.412 [0.319, 0.505] | 0.366 [0.293, 0.439] |
| deal_point   |  97 | 0.525 [0.442, 0.607] | 0.763 [0.670, 0.845] | 0.89 | 0.746 [0.660, 0.828] | 0.613 [0.547, 0.676] |
| glossary     |  88 | 0.531 [0.450, 0.614] | 0.602 [0.500, 0.705] | 0.82 | 0.577 [0.477, 0.678] | 0.549 [0.467, 0.632] |

### Per-dataset — agentic (max_iters=3, secondary)

| Dataset | n | answer-score [95% CI] | source-recall [95% CI] | source-prec. | source-F1 [95% CI] | combined [95% CI] |
|---|---|---|---|---|---|---|
| fund_fee     | 100 | 0.690 [0.600, 0.780] | 0.590 [0.490, 0.680] | 0.86 | 0.590 [0.490, 0.680] | 0.650 [0.568, 0.726] |
| entity       | 100 | 0.712 [0.623, 0.798] | 0.830 [0.750, 0.900] | 0.92 | 0.830 [0.750, 0.900] | 0.759 [0.687, 0.828] |
| legal_clause | 100 | 0.478 [0.402, 0.557] | 0.780 [0.700, 0.860] | 0.84 | 0.715 [0.633, 0.793] | 0.573 [0.506, 0.640] |
| deal_point   |  97 | 0.548 [0.467, 0.630] | 0.928 [0.876, 0.969] | 0.94 | 0.907 [0.849, 0.957] | 0.692 [0.635, 0.746] |
| glossary     |  88 | 0.553 [0.472, 0.632] | 0.659 [0.557, 0.750] | 0.81 | 0.642 [0.544, 0.739] | 0.589 [0.508, 0.667] |

### Headline split by answer family (pooled across all 5 datasets)

We **do not average a verbatim-number set against a paragraph set.** Three families, by how the
gold is scored:
- **number/date** — verbatim-exact: numeric within `tolerance`, or ISO-date equality (0/1).
  Folds the 100 numeric golds (fund_fee 99 + entity 1) and the 24 entity dates → n=124.
- **short-categorical** — discrete labels scored by soft token-F1 but on short golds: the 21
  MAUD bool deal-points + text golds ≤4 tokens (entity status/country/jurisdiction/legal_form,
  legal_clause category/contract_id, glossary register) → n=153.
- **long-free-text** — text golds ≥5 tokens (legal clauses, MAUD clause_text/answers, glossary
  definitions) → n=208.

Per-family cells with **n<15 are suppressed**; on this corpus every family clears that bar.
For long-free-text we report **exact-match** (normalized full-string equality) **alongside the
soft token-F1** (`answer_score`); exact-match is low **by design** — that is the honest number.

| Family | n | answer-score (soft) [95% CI] | exact-match | source-recall [95% CI] | source-F1 [95% CI] | combined [95% CI] |
|---|---|---|---|---|---|---|
| **single-pass** | | | | | | |
| number/date       | 124 | 0.565 [0.476, 0.653] | 0.565 | 0.516 [0.427, 0.605] | 0.516 [0.427, 0.605] | 0.545 [0.465, 0.626] |
| short-categorical | 153 | 0.532 [0.456, 0.609] | 0.497 | 0.569 [0.490, 0.647] | 0.564 [0.486, 0.643] | 0.545 [0.477, 0.612] |
| long-free-text    | 208 | 0.397 [0.346, 0.449] | **0.106** | 0.611 [0.543, 0.678] | 0.577 [0.513, 0.641] | 0.469 [0.421, 0.518] |
| **agentic** | | | | | | |
| number/date       | 124 | 0.734 [0.653, 0.806] | 0.734 | 0.661 [0.573, 0.742] | 0.661 [0.573, 0.742] | 0.705 [0.634, 0.774] |
| short-categorical | 153 | 0.707 [0.636, 0.776] | 0.667 | 0.817 [0.752, 0.876] | 0.809 [0.747, 0.866] | 0.748 [0.691, 0.801] |
| long-free-text    | 208 | 0.436 [0.387, 0.486] | **0.115** | 0.774 [0.716, 0.832] | 0.731 [0.676, 0.788] | 0.554 [0.511, 0.598] |

**Reading the family split.** Long-free-text is the hard regime: soft token-F1 ≈ 0.40–0.44 but
**exact-match ≈ 0.11** — the model reproduces most of the right *tokens* of a clause/definition
yet almost never the verbatim paragraph (and verbatim is not really the right bar for free-text;
the soft F1 is the fair read). number/date and short-categorical are roughly twice as strong on
the answer (exact-match ≈ 0.50–0.57 single-pass, 0.67–0.73 agentic).

### Source-recall vs source-F1 (this is **under-citation/refusal**, not over-citation)

We report **source-recall separately from source-F1**, and the breakdown contradicts an
"over-citation" reading of the low F1. Mean source **precision is high** (0.82–0.96 single-pass)
while **recall is the binding metric** (0.45–0.76). The reason: by the IR convention in
`eval/metrics.prf1` an item that **cites nothing** scores `(P=1.0, R=0.0)` — so the high mean
precision is *inflated by refusals*, and the F1 shortfall is a **recall** shortfall, not a
precision (over-citation) one. Decomposing each run:

| metric | single-pass | agentic |
|---|---|---|
| no-citation rate (= insufficient-context refusal) | 15–52% | 4–27% |
| among **citing** items: precision ≈ recall ≈ F1 | 0.75–0.94 | 0.76–0.97 |
| multi-citation rate (≥2 cited rows) | 0–21% | 0–21% |

When the model *does* cite, it cites **~1 mostly-correct row** (precision≈recall, multi-cite
≤21%, and only `legal_clause` shows mild over-citation R>P). So low source-F1 here means the
model **declined to cite** (refused / insufficient context), not that it over-cited. This is the
lever agentic moves: it slashes the no-citation/refusal rate (e.g. `legal_clause` insufficient-
context **0.52 → 0.10**, `entity` 0.37 → 0.09, `fund_fee` 0.42 → 0.27, `deal_point` 0.15 → 0.04),
which is why agentic source-recall and combined reward rise across the board.

### Honest headline

- **Agentic uniformly improves combined reward** over single-pass on all five datasets
  (fund_fee 0.51→0.65, entity 0.54→0.76, legal_clause 0.37→0.57, deal_point 0.61→0.69,
  glossary 0.55→0.59) — almost entirely by cutting the insufficient-context refusal rate and
  thereby raising source-recall; it lifts the answer too on the lookup-style sets (fund_fee,
  entity) but barely on the long-clause sets.
- **Real legal/financial free-text scores below the synthetic benchmark**, as expected:
  `legal_clause` (100% long clauses) is the floor (single-pass combined 0.37), and the pooled
  long-free-text family sits at combined 0.47 single-pass. These low numbers are the honest,
  expected result on real CUAD/MAUD/SEC/GLEIF/CFTC text — not a regression.

### Disclosures and caveats (honesty stance)

- **Anchor-leakage / retrieval-triviality.** Every mined question embeds the row's **verbatim
  unique key** (`eval/qa/mine.py` `_pick_anchor`), so FTS/BM25 resolves the gold row trivially
  and retrieval is **not exercised** by these sets. **O11 is scoped to "the gold is
  non-circular" (computed + re-verified from the corpus, never the LLM's) — NOT to retrieval
  realism.** Do not read these source metrics as a retrieval benchmark; the channel-isolated,
  key-free retrieval A/B (O12/S20, `eval/queries.py:RANKING_QUERY_IDS`) is the instrument for
  retrieval lift.
- **No cross-corpus significance.** We deliberately do **not** test these scores for
  significance against the 150-item synthetic benchmark: it is a **different corpus** (unpaired
  and confounded by content, answer-type mix, and difficulty), so any such comparison would be
  invalid. The synthetic numbers are referenced only as a qualitative expectation.
- **Data-layer caveats (data-curation domain).** CUAD `governing_law` is **paragraph-polluted at
  the data-fetcher layer** (`scripts/fetch_cuad.py`) — the field value carries surrounding
  contract prose, which hurts that field's readability/exact-match; the gold remains valid (it is
  exactly the corpus value). MAUD `governing_law` is **100% NaN by design** (not a mined field).
- **Corpus composition.** The mined corpus is **number- and text-dominant with no list/table
  items** (the v1 mining method is single-row lookup + free-text), so the `list`/`table` typed
  scorers are not exercised here. Multi-row list/table mining is a documented follow-up.
- **Reward-extraction sensitivity (see KB).** `reward.py` uses `CORRECT_BAR≈0.999` for
  number/date/bool, so an **extraction miss is indistinguishable from a wrong answer**, and the
  typed-field fill-rate is the dominant confound for any cross-model comparison. These five runs
  are a **single answerer (llama3:8b)** baseline, so no "best answerer" claim is made; the
  extraction-bias audit (O13/S19) is required before any multi-model ranking.
