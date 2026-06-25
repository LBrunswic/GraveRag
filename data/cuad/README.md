# Real sample — CUAD legal-clause table

A small, license-clean slice of **real** legal-contract clause data, paired with
the synthetic trading-floor corpus in `data/synthetic/`. It adds long-form,
expert-annotated legal language (governing law, license grants, liability caps,
termination, …) that the synthetic corpus lacks.

> **Usage: test-only — never train/finetune.** Real, openly-licensed data for
> *evaluation only* (mirrors the locked intent: no training on real held-out data).

## Source

- **Dataset:** CUAD v1 — Contract Understanding Atticus Dataset
- **Repo:** https://github.com/TheAtticusProject/cuad
- **Data ZIP (fetched):** https://raw.githubusercontent.com/TheAtticusProject/cuad/main/data.zip
- **HF mirror (fallback):** https://huggingface.co/datasets/theatticusproject/cuad-qa
- **Fetched:** 2026-06-25 with the descriptive `User-Agent`: `TabCL demo leo@brunswic.fr`
- **Paper:** Hendrycks, Burns, Chen, Ball — *CUAD: An Expert-Annotated NLP
  Dataset for Legal Contract Review* (arXiv:2103.06268).

CUAD ships `CUADv1.json` in SQuAD/extractive-QA format: **510 commercial
contracts × 41 clause categories** (Governing Law, Effective Date, Expiration
Date, Cap On Liability, License Grant, Anti-Assignment, …), each with the full
contract text and expert-annotated extractive answer spans. We flattened it to
**one row per (contract, clause_category)** whose answer span is a real, non-empty
clause (≥ 15 chars), sampling across **diverse contracts and all 41 categories**,
and back-filling `governing_law` from each contract's own Governing Law clause.

## License

**CC BY 4.0** — https://creativecommons.org/licenses/by/4.0/ . Commercial and
non-commercial use permitted; **attribution required**; small-sample
redistribution permitted.

> Contains data from CUAD/MAUD © The Atticus Project, licensed under CC BY 4.0
> (https://creativecommons.org/licenses/by/4.0/).

## Files

| File | Rows | Cols | Sheet | Description |
|---|---|---|---|---|
| `legal_clause_table.xlsx` / `.csv` | 410 | 5 | `cuad_clauses` | One row per (contract, clause_category). |

**Columns:** `contract_id`, `contract_title`, `clause_category`, `clause_text`,
`governing_law`.

- `contract_id` — stable `cuad_NNN` index into CUADv1.json (211 distinct contracts sampled).
- `contract_title` — original CUAD contract filename/title.
- `clause_category` — one of the 41 CUAD categories (all 41 present, ~10 rows each).
- `clause_text` — the extracted answer span (whitespace-collapsed, truncated to 1000 chars).
- `governing_law` — the same contract's Governing Law clause span (truncated to
  400 chars; **96% populated** — blank where the contract has no annotated
  governing-law clause).

## Reproduce

```
python scripts/fetch_cuad.py --out data/cuad
# or reuse an already-downloaded zip to skip the ~18 MB download:
python scripts/fetch_cuad.py --zip-cache /tmp/atticus_cache/cuad_data.zip --out data/cuad
```
