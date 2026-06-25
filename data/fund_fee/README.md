# Real sample — SEC Mutual Fund Prospectus Risk/Return Summary (FEE table)

A small, license-clean slice of **real** mutual-fund fee data: one row per fund
**share class**, with the prospectus fee-table figures (expense ratio, management
fee, 12b-1, sales load, etc.) pivoted into clean columns. Private-banking / fund
flavour to complement the trading-floor corpus in `data/synthetic/`.

> **Usage: test-only — never train/finetune.** Real, openly-licensed data for
> *evaluation only* (mirrors the locked intent: no training on real held-out data).

## Source

- **Dataset:** SEC Mutual Fund Prospectus Risk/Return Summary Data Sets
- **Landing page:** https://www.sec.gov/data-research/sec-markets-data/mutual-fund-prospectus-riskreturn-summary-data-sets
- **Quarter downloaded:** 2024 Q4
- **Data ZIP (fetched):** https://www.sec.gov/files/dera/data/mutual-fund-prospectus-risk/return-summary-data-sets/2024q4_rr1.zip
  (note the embedded slash `.../mutual-fund-prospectus-risk/return-summary-data-sets/...`
  and the `_rr1.zip` suffix — verified live)
- **Fetched:** 2026-06-25 with the SEC-required descriptive `User-Agent`:
  `TabCL demo leo@brunswic.fr`

Each quarterly ZIP holds tab-delimited (`.tsv`) tables — `sub` (submissions /
registrants, PK `adsh`), `num` (numeric XBRL facts; the fee numbers), `txt`
(text facts, ~186 MB, **not used**), `tag`, `lab`, `cal`. We read the full
`sub.tsv` and a head-slice of `num.tsv`, filtered to the Risk/Return fee tags,
then pivoted tag → column keyed by `(adsh, series, class)`.

## License

**U.S. Government work → public domain** (17 U.S.C. §105). SEC EDGAR data is not
subject to copyright and is free to use and redistribute. No attribution
required (attribution to the SEC is courteous). Redistribution-safe.

SEC access policy: automated requests must send a descriptive `User-Agent`
identifying the requester (name + contact), and the service is rate-limited.

## Schema (one row per fund share-class)

`fund_fee_table.{csv,xlsx}` — xlsx sheet name **`fund_fee`**. 400 rows, 11 columns:

| Column | Source XBRL tag | Meaning | Units |
|---|---|---|---|
| `fund_id` | `adsh`_`series`_`class` | stable unique row id (accession + S/C numbers) | string |
| `fund_name` | `sub.name` | registrant / trust name | string |
| `share_class` | `num.class` | SEC class id (C-number); blank = series-level (single-class) | string |
| `expense_ratio` | `ExpensesOverAssets` | gross/total annual expense ratio | decimal (0.0075 = 0.75%) |
| `management_fee` | `ManagementFeesOverAssets` | management fee | decimal |
| `distribution_12b1_fee` | `DistributionAndService12b1FeesOverAssets` | 12b-1 distribution/service fee | decimal |
| `other_expenses` | `OtherExpensesOverAssets` | other expenses | decimal |
| `net_expense_ratio` | `NetExpensesOverAssets` | net expense ratio (after waivers) | decimal |
| `fee_waiver` | `FeeWaiverOrReimbursementOverAssets` | waiver/reimbursement (usually **negative**) | decimal |
| `expense_example_1yr` | `ExpenseExampleYear01` | hypothetical 1-yr cost on a $10,000 investment | **USD dollars**, not a ratio |
| `max_sales_charge` | `MaximumSalesChargeImposedOnPurchasesOverOfferingPrice` | max front-end sales load | decimal (0.0575 = 5.75%) |

**Quirks / notes**
- All `*OverAssets` / `*OverOfferingPrice` fee fields carry XBRL `uom="pure"` →
  stored as **decimal ratios** (`0.0075` = 0.75%), not percent.
- `expense_example_1yr` is the **one dollar-valued** column (`uom="USD"`), e.g.
  `77.0` = a $77 hypothetical first-year cost. It is *not* a ratio.
- `fee_waiver` is typically **negative** (a reduction); `net_expense_ratio ≈
  expense_ratio + fee_waiver` (holds within 1 bp for ~98% of rows that report all
  three).
- The dataset carries **no human-readable series/class names** — only SEC
  `series` (S-number) and `class` (C-number) identifiers. `fund_name` is the
  registrant/trust, so several share classes can share a `fund_name`; each row is
  still uniquely keyed by `fund_id`.
- Sample: 400 share-class rows across 129 registrant trusts; 98 trusts contribute
  multiple share classes (distinct fees per class), 97 rows are single-class
  (blank `share_class`). Files are ~47 KB (csv) / ~30 KB (xlsx).

## Reproduce

```
python scripts/fetch_fund_fee.py --quarter 2024q4 --out data/fund_fee
# or reuse an already-downloaded zip to skip the ~39 MB download:
python scripts/fetch_fund_fee.py --zip-cache /tmp/sec_rr_2024q4.zip --out data/fund_fee
```
