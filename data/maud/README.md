# Real sample — MAUD deal-point table

A small, license-clean slice of **real** merger-agreement deal-point data, paired
with the synthetic trading-floor corpus in `data/synthetic/`. It adds
expert-categorised legal "deal points" (consideration type, MAE carve-outs,
no-shop / fiduciary-out, matching rights, closing conditions, …) with supporting
clause spans — a categorical-answer + long-text schema distinct from CUAD's.

> **Usage: test-only — never train/finetune.** Real, openly-licensed data for
> *evaluation only* (mirrors the locked intent: no training on real held-out data).

## Source

- **Dataset:** MAUD — Merger Agreement Understanding Dataset
  (curated from the American Bar Association 2021 Public Target Deal Points Study).
- **Repo:** https://github.com/TheAtticusProject/maud
- **Data ZIP (fetched):** https://raw.githubusercontent.com/TheAtticusProject/maud/main/data.zip
- **HF mirror (fallback):** https://huggingface.co/datasets/theatticusproject/maud
- **Fetched:** 2026-06-25 with the descriptive `User-Agent`: `TabCL demo leo@brunswic.fr`
- **Paper:** Wang et al. — *MAUD: An Expert-Annotated Legal NLP Dataset for
  Merger Agreement Understanding* (arXiv:2301.00876).

MAUD ships processed long-format CSVs (`MAUD_test.csv` / `MAUD_dev.csv` /
`MAUD_train.csv`) covering **152 merger agreements × 92 deal-point questions**
(split by sub-question into ~144 distinct deal points), each with an expert
**categorical answer** and the supporting clause **text** span. We used the
`data_type == 'main'` rows (real expert annotations, not the synthetic
counterfactual/abridged rows) from `MAUD_test.csv` + `MAUD_dev.csv` (which
already cover all 152 agreements and all 144 deal points), and flattened to
**one row per (agreement, deal_point)**, sampling across **diverse agreements
and all deal points**.

## License

**CC BY 4.0** — https://creativecommons.org/licenses/by/4.0/ . Commercial and
non-commercial use permitted; **attribution required**; small-sample
redistribution permitted.

> Contains data from CUAD/MAUD © The Atticus Project, licensed under CC BY 4.0
> (https://creativecommons.org/licenses/by/4.0/).

## Files

| File | Rows | Cols | Sheet | Description |
|---|---|---|---|---|
| `deal_point_table.xlsx` / `.csv` | 400 | 5 | `maud_deal_points` | One row per (agreement, deal_point). |

**Columns:** `agreement_id`, `deal_point`, `answer`, `clause_text`, `governing_law`.

- `agreement_id` — MAUD `contract_NN` id (142 of 152 distinct agreements sampled).
- `deal_point` — short deal-point label = the MAUD question (minus its trailing
  `-Answer`) plus the sub-question when present; all 144 deal points present.
- `answer` — the expert categorical answer label (e.g. `All Cash`, `Yes`/`No`,
  multi-label deal-protection strings; truncated to 400 chars). **100% populated.**
- `clause_text` — the supporting clause span (whitespace-collapsed, truncated to
  700 chars; MAUD's own `<omitted>` markers are preserved). **100% populated.**
- `governing_law` — **intentionally blank** (empty / `NaN` on reload): MAUD's deal
  points cover merger mechanics, not the agreement's governing-law clause. Kept
  for schema parity with the CUAD table / canonical ontology.

## Reproduce

```
python scripts/fetch_maud.py --out data/maud
# or reuse an already-downloaded zip to skip the ~33 MB download:
python scripts/fetch_maud.py --zip-cache /tmp/atticus_cache/maud_data.zip --out data/maud
```
