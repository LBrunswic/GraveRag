# CUAD + MAUD legal datasets onboarded as tabular real samples — 2026-06-25

**Confidence:** high (built + verified in `tabcl`; licenses web-confirmed CC BY 4.0).

## What & why
Onboarded two openly-licensed legal datasets from **The Atticus Project** into the
corpus as small, clean **tabular** real samples — directly closing realism-backlog
item #1 ("thin legal text — no CUAD clause sample vendored"). Both add real
long-form legal language + a categorical-answer schema the synthetic corpus lacked.

## Sources (verified, direct raw download — no HF auth needed)
- **CUAD v1** — repo `github.com/TheAtticusProject/cuad`; data ZIP
  `https://raw.githubusercontent.com/TheAtticusProject/cuad/main/data.zip` (~18 MB,
  `main` branch). Inside: `CUADv1.json` (40 MB, SQuAD/extractive-QA), `test.json`,
  `train_separate_questions.json`. HF mirror `theatticusproject/cuad-qa` (fallback).
  Paper Hendrycks et al. arXiv:2103.06268.
- **MAUD** — repo `github.com/TheAtticusProject/maud`; data ZIP
  `https://raw.githubusercontent.com/TheAtticusProject/maud/main/data.zip` (~33 MB,
  `main` branch). Inside: full contract `.txt` files + processed long-format CSVs
  `MAUD_{train,dev,test}.csv` + `raw/{main,abridged,counterfactual}.csv`. HF mirror
  `theatticusproject/maud`. Paper Wang et al. arXiv:2301.00876 (EMNLP 2023).
- **LICENSE = CC BY 4.0 for BOTH** (web-confirmed 2026-06-25 on atticusprojectai.org +
  HF). Attribution required; commercial use OK; small-sample redistribution OK.
  **NOTE:** the GitHub API reports `license: None` for both repos (no SPDX LICENSE
  file) — the CC BY 4.0 grant lives on the Atticus site / dataset cards, not a repo
  LICENSE file. **We now VENDOR samples → attribution obligation is LIVE** (previously
  the KB said "we don't vendor CUAD, so no obligation"). Required credit line:
  *"Contains data from CUAD/MAUD © The Atticus Project, licensed under CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/)."*

## Data shapes learned
- **CUAD `CUADv1.json`**: `{version:'aok_v1.0', data:[{title, paragraphs:[{context,
  qas:[{id, question, answers:[{text, answer_start}], is_impossible}]}]}]}`. 510
  contracts; each has exactly **41 category questions** ("Highlight the parts ...
  related to '<Category>' ..."); category parsed via regex `related to "([^"]+)"`.
  Many qas are `is_impossible`/empty; **6,202 (contract,category) pairs have a real
  answer span ≥15 chars**. Per-category contract coverage ranges from 13 (Source
  Code Escrow) to 507 (Document Name); **Governing Law present in 435 contracts**.
- **MAUD processed CSVs** are a clean LONG format: columns `data_type, contract_name,
  text, answer, label, question, subquestion, text_type, id, category`. `data_type ∈
  {main, abridged, counterfactual/rare_answers}` — **only `main` is real expert
  annotation** (use it; abridged/counterfactual are synthetic augmentation). 152
  agreements, 92 `question`s, 22 `text_type`s. The **unique deal-point key** is
  `clean(question) + ': ' + subquestion` (strip trailing `-Answer`) → **144 distinct
  deal points, (contract, deal_point) is exactly unique (0 dups across 20,623 main
  rows)**. `text`/clause spans are LONG (median 3.7k, max 16.8k chars) and contain
  MAUD's own `<omitted>` redaction markers. **test+dev alone cover all 152 agreements
  + all 144 deal points (≥5 each)** → the fetcher skips the 81 MB train member.
  MAUD has **no governing-law deal point** → `governing_law` left blank by design.

## What was built (deliverables)
- `scripts/fetch_cuad.py` → `data/cuad/legal_clause_table.{csv,xlsx}` (sheet
  `cuad_clauses`) + `data/cuad/README.md`. **410 rows × 5 cols**:
  `contract_id, contract_title, clause_category, clause_text, governing_law`.
  One row per (contract, clause_category), best=longest answer span ≥15 chars,
  `governing_law` back-filled from the same contract's Governing Law clause.
  All 41 categories (~10 each, even-spaced across contracts), **211 distinct
  contracts**, governing_law 96% filled (395/410), clause_text 100%, key unique.
  CSV 276 KB / xlsx 90 KB. clause_text truncated to 1000 chars, governing_law 400.
- `scripts/fetch_maud.py` → `data/maud/deal_point_table.{csv,xlsx}` (sheet
  `maud_deal_points`) + `data/maud/README.md`. **400 rows × 5 cols**:
  `agreement_id, deal_point, answer, clause_text, governing_law`. One row per
  (agreement, deal_point) from `data_type=='main'`, breadth-first round-robin over
  all 144 deal points with a **coprime-stride (g*97 mod n) agreement scatter** →
  **142 distinct agreements**, answer + clause_text 100% filled, key unique,
  `governing_law` empty by design (reads back as float64 NaN). CSV 324 KB / xlsx 71 KB.
  clause_text truncated to 700, answer to 400.
- Both fetchers follow house style (`fetch_real_sample.py`): `USER_AGENT="TabCL demo
  leo@brunswic.fr"`, urllib download with `--zip-cache` reuse (default cache
  `/tmp/atticus_cache/*.zip`), deterministic build, write BOTH .csv + .xlsx.
  Fresh-download path tested; output is byte-identical on re-run (deterministic).

## Ontology alignment notes (for tabular-rag-expert)
- Both tables expose `clause_text` (free-text legal span) — aligns with the
  canonical `clause_text`/free-text-note field.
- CUAD `governing_law` aligns with canonical `governing_law`; values are full clause
  spans (e.g. "...governed by the laws of the State of New York..."), not normalized
  jurisdiction tokens — a normalizer could extract State/English-law from them.
- CUAD `clause_category` (41 labels) and MAUD `deal_point` (144 labels) are new
  categorical facet columns — candidate new ontology family "legal clause/deal-point
  category". MAUD `answer` is a categorical expert label (Yes/No/All Cash/…).
- MAUD `governing_law` is intentionally all-empty (schema parity only); flag to RAG
  so it is not treated as a populated filter field.

## Gaps / caveats
- MAUD `governing_law` 0% populated (no source field). Could be enriched by parsing
  the vendored MAUD contract `.txt` files for a governing-law clause — out of scope
  here, error-prone; left blank per spec.
- CUAD `governing_law` duplicates `clause_text` on the 41 "Governing Law" category
  rows (same span) — expected given the back-fill rule.
- Long legal spans are truncated (1000 / 700 chars) to keep each file <1 MB; full
  spans live in the cached source zips if ever needed.
- MANIFEST.md does not yet count these new `data/cuad` + `data/maud` tables (the
  manifest generator scans `data/synthetic` + `data/real_sample`); recommend adding
  them + the CC BY 4.0 Atticus credit line to `data/MANIFEST.md` (owner: this expert,
  separate change).
