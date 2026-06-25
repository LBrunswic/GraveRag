# SEC Mutual Fund Prospectus Risk/Return Summary — FEE table onboarding (2026-06-25)

**Confidence:** high (downloaded + parsed live).
**Scope:** added a second real public sample to the corpus — mutual-fund (private-banking) FEE rows.

## Source + exact URL (verified live 2026-06-25)
- Landing: https://www.sec.gov/data-research/sec-markets-data/mutual-fund-prospectus-riskreturn-summary-data-sets
  (HTML 403s WebFetch, but `curl` with the SEC `User-Agent "TabCL demo leo@brunswic.fr"` returns 200).
- **ZIP pattern (note the embedded slash + `_rr1.zip` suffix):**
  `https://www.sec.gov/files/dera/data/mutual-fund-prospectus-risk/return-summary-data-sets/<YYYY>q<Q>_rr1.zip`
  — NOT the obvious `.../riskreturn-summary-data-sets/<q>.zip`. `2024q4_rr1.zip` = HTTP 200, ~39 MB.
- **License:** U.S.-gov work → public domain (17 U.S.C. §105). Redistribution-safe, no attribution required.

## Structure (differs from the Financial Statement Data Sets)
- Members are **`.tsv`** (not `.txt`): `sub.tsv`, `num.tsv`, `txt.tsv` (~186 MB — skip), `tag.tsv`, `lab.tsv`,
  `cal.tsv`, `readme.htm`, `rr1-metadata.json`. (2024q4 has no `pre`/`ren`.)
- `num.tsv` cols: `adsh, tag, version, ddate, uom, series, class, measure, document, otherdims, iprx, value,
  footnote, footlen, dimn, dcml`. **Share-class key = `(adsh, series, class)`**; `series`=S-number (fund),
  `class`=C-number (share class). 2024q4 `num.tsv` ≈ 232k rows (small → read whole).
- `sub.tsv` PK `adsh`; `name` = registrant/trust. **No human-readable series/class names anywhere in the ZIP**
  (only S/C identifiers). `txt.tsv` has `TradingSymbol` (ticker per class) + `PortfolioCompanyNameTextBlock`
  (fund+class name, but `class` empty → keyed by series/iprx, unreliable to join per-class).

## Fee tag inventory (XBRL Risk/Return taxonomy, exact spellings + units)
All `*OverAssets`/`*OverOfferingPrice` carry `uom="pure"` → **decimal ratios** (0.0075 = 0.75%):
`ExpensesOverAssets`(gross), `ManagementFeesOverAssets`, `DistributionAndService12b1FeesOverAssets`,
`OtherExpensesOverAssets`, `NetExpensesOverAssets`, `FeeWaiverOrReimbursementOverAssets` (usually **negative**),
`MaximumSalesChargeImposedOnPurchasesOverOfferingPrice`. **One exception:** `ExpenseExampleYear01` carries
`uom="USD"` → **dollar** amount (hypothetical 1-yr cost on $10,000), NOT a ratio.
Identity holds: `NetExpensesOverAssets ≈ ExpensesOverAssets + FeeWaiver...` within 1 bp for ~98% of rows.
Other available-but-unused tags: `AcquiredFundFeesAndExpensesOverAssets`, `MaximumDeferredSalesCharge*`,
`RedemptionFee*`, `ExpenseExampleYear{03,05,10}`, `ExpenseExampleNoRedemptionYear*`.

## Deliverables
- `scripts/fetch_fund_fee.py` — re-runnable fetcher mirroring `fetch_real_sample.py` (same UA, head-slice
  streaming via `read_member_lines`, writes csv+xlsx, `--zip-cache` for offline). Pivots tag→column keyed by
  `(adsh, series, class)`, drops all-core-null rows, caps per-registrant for fund diversity.
- `data/fund_fee/fund_fee_table.{csv,xlsx}` (xlsx sheet **`fund_fee`**) — 400 share-class rows, 11 cols,
  ~47 KB / ~30 KB. 129 trusts; 98 multi-class; 97 single-class (blank `share_class`).
- `data/fund_fee/README.md` — source, license, schema, quirks.

## Ontology hooks for tabular-rag-expert (NEW fund-fee family)
Columns (order): `fund_id, fund_name, share_class, expense_ratio, management_fee, distribution_12b1_fee,
other_expenses, net_expense_ratio, fee_waiver, expense_example_1yr, max_sales_charge`.
- `fund_id` = `adsh[_series][_class]` (unique). `share_class` = C-number or blank.
- **All fee ratios are decimals; `expense_example_1yr` is USD.** Synonyms RAG may see in the wild:
  expense_ratio↔"total/gross expense ratio/TER", net_expense_ratio↔"net expense ratio (after waivers)",
  distribution_12b1_fee↔"12b-1 fee", max_sales_charge↔"front-end load/sales charge".
- Answerable lookups: "net expense ratio of class <C-number>", "funds with a front-end load over 5%",
  "management fee for <trust>".

## Recommended plan.md note
Corpus now has **two** real public samples (EDGAR financial statements + this fund-fee table). If `MANIFEST.md`
is meant to enumerate all real samples, add the `data/fund_fee/` family there (separate task — did not touch
MANIFEST/RAG/eval here, per scope).
