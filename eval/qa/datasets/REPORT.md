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
