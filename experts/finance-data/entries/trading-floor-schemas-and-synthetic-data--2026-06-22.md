---
topic: Trading-floor spreadsheet schemas, synthetic financial data generation, and small real public samples
expert: finance-data-expert
date: 2026-06-22
sources:
  - https://en.wikipedia.org/wiki/International_Securities_Identification_Number
  - https://en.wikipedia.org/wiki/CUSIP
  - https://www.gleif.org/en/about-lei/iso-17442-the-lei-code-structure
  - https://en.wikipedia.org/wiki/Legal_Entity_Identifier
  - https://en.wikipedia.org/wiki/Day_count_convention
  - https://www.isda.org/2008/12/22/30-360-day-count-conventions/
  - https://en.wikipedia.org/wiki/Credit_Support_Annex
  - https://jollycontrarian.com/index.php/Independent_Amount,_Threshold_and_Minimum_Transfer_Amount_-_CSA_Provision
  - https://github.com/sdv-dev/SDV
  - https://github.com/arthurdejong/python-stdnum/blob/master/stdnum/cusip.py
  - https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets
  - https://github.com/czyssrs/FinQA
  - https://github.com/czyssrs/ConvFinQA
  - https://huggingface.co/datasets/theatticusproject/cuad-qa
  - https://www.atticusprojectai.org/cuad/
confidence: high
---

# Trading-floor spreadsheet schemas, synthetic financial data generation, and small real public samples

## Key takeaways
- **Five synthetic table families cover trading-floor realism well**: (1) Trade Blotter, (2) Swap/Bond
  Term Sheets, (3) Positions & P&L, (4) Counterparty/ISDA/CSA register, (5) a small "market reference"
  / instrument-static sheet. Mix them into multi-sheet `.xlsx` workbooks with cross-references
  (trade_id, counterparty LEI, ISIN) so join-style queries are answerable.
- **Make synthetic IDs well-formed, not random** — use real check-digit math so they pass validators and
  "look" institutional. ISIN = 2-letter country + 9-char NSIN + 1 Luhn digit (12 total). CUSIP = 8 chars
  + 1 "mod-10 double-add-double" digit (9 total). LEI = 4-char LOU prefix + `00` + 12-char entity body +
  2 ISO 7064 MOD 97-10 check digits (20 total). Generate/validate with the `python-stdnum` library
  (`stdnum.isin`, `stdnum.cusip`, `stdnum.lei`) — it has both validate and `calc_check_digit`/`compact`
  helpers, so you never hand-roll the math.
- **Library stack**: `Faker` (or `mimesis`, faster) for atomic fields (names, dates, currencies, free
  text); `python-stdnum` for valid identifiers; `numpy`/`pandas` for distributions and correlated
  numerics; **`SDV`** (GaussianCopula / CTGAN / TVAE, plus multi-table `HMASynthesizer`) only if you want
  to *learn* joint distributions from a real seed table. For a from-scratch demo corpus, Faker+numpy+rules
  is simpler and fully controllable; reserve SDV for when realism of joint distributions matters.
- **Day-count + leg conventions are the main "domain tells"**: 30/360 (US corp/muni bonds), ACT/360
  (money-market & most USD/EUR floating legs), ACT/365F (GBP), ACT/ACT ISDA (govt bonds / ISDA floating).
  Post-LIBOR floating indices: **SOFR** (USD), **€STR/EURIBOR** (EUR), **SONIA** (GBP), **TONA** (JPY).
- **Best small real sample = SEC EDGAR Financial Statement Data Sets** — US-government work, effectively
  public domain (the datahub.io repackaging labels it ODC-PDDL-1.0); one quarterly zip = 4 tab-delimited
  tables (`sub/num/tag/pre`). Redistribution-safe. For QA-style finance tables use **FinQA / ConvFinQA
  (MIT)**; for legal/contract clause tables use **CUAD**.
- **CORRECTION to surface**: the expert charter and `knowledge.md` say CUAD is **CC0** — it is actually
  **CC BY 4.0** (attribution required; commercial use OK). Not public domain. Adjust attribution handling.

## Details

### Identifier formats (verified — use these rules to mint well-formed synthetic IDs)

**ISIN (ISO 6166) — 12 chars.** `CC` (ISO 3166-1 alpha-2 country) + `NNNNNNNNN` (9-char NSIN) + `D`
(check digit). Check digit = **Luhn mod-10**: convert any letters to numbers (A=10 … Z=35), expand to a
digit string, from the rightmost digit double every second digit, sum digits, check digit makes the total
a multiple of 10. Example: Apple `US0378331005` (NSIN `037833100`, check `5`). US/CA ISINs embed the
CUSIP: `US` + 9-char CUSIP + Luhn digit.

**CUSIP — 9 chars.** 6-char issuer (CUSIP-6) + 2-char issue + 1 check digit. Check digit =
**"Modulus 10 Double Add Double"** (Luhn variant): letters A=10…Z=35 (also `*`=36, `@`=37, `#`=38),
double every second value, sum the *digits* of each weighted value, check digit = `(10 − (sum mod 10))
mod 10`. (Same algorithm as `stdnum.cusip`.)

**LEI (ISO 17442) — 20 chars.** chars 1–4 = LOU prefix; chars 5–6 = reserved `00`; chars 7–18 = entity
body (no embedded meaning); chars 19–20 = check digits via **ISO/IEC 7064 MOD 97-10**. To compute:
take the 18-char body, convert letters to digits (A=10…Z=35), append `00`, take number mod 97, check =
`98 − remainder`, zero-pad to 2. Valid check pairs are `02`–`98` (never `00`,`01`,`99`).

> Synthetic strategy: pick a plausible country/LOU prefix, random body, then *compute* the real check
> digit. This yields IDs that pass `python-stdnum` validation but reference nothing real.

### Day-count & swap/bond conventions (the realism cues)

| Convention | Typical use |
|---|---|
| 30/360 (Bond Basis) | US corporate & municipal bonds, many fixed swap legs |
| ACT/360 | Money-market, USD/EUR floating legs, FX swaps |
| ACT/365F | GBP instruments, some loans |
| ACT/ACT (ISDA) | Government bonds (UST), ISDA-defined floating accrual |

Floating index by currency (post-LIBOR cessation 2021–2023): USD→SOFR, EUR→€STR/EURIBOR, GBP→SONIA,
JPY→TONA, CHF→SARON. Payment frequency: fixed legs often Annual/Semi; floating Quarterly. Business-day
convention: Modified Following. Governing law for ISDA/CSA: **English law** or **New York law**
(dominant), occasionally Japanese/French.

### Proposed synthetic schemas (concrete columns + realistic ranges)

**1. Trade Blotter** (one row per trade)

| column | type | realistic values |
|---|---|---|
| trade_id | str | `TRD-2026-000123` |
| trade_date / timestamp | date/datetime | 2023–2026, business days |
| book / desk | enum | RATES, CREDIT, FX, EQ, GOVT, COMMOD |
| trader | str | Faker name or trader code `JSMITH` |
| instrument_type | enum | IRS, CDS, FX_SPOT, FX_FWD, BOND, EQUITY, OPTION |
| direction | enum | BUY/SELL; PAY/RECEIVE (swaps); pay-fixed flag |
| notional | float | IRS 1M–1B (mode 10–250M); CDS 1–50M; FX 1–500M |
| currency | enum | USD, EUR, GBP, JPY, CHF, CAD, AUD |
| price_or_rate | float | swap fixed 0.5–6%; bond price 80–120; FX near market; equity px |
| counterparty | str / FK | links to counterparty register (by name + LEI) |
| isin / cusip | str | well-formed (bonds/equities/options) |
| status | enum | NEW, CONFIRMED, SETTLED, AMENDED, CANCELLED |
| comments | free text | "client unwind", "rolled from Q1", ~20–40% populated |

**2. Swap / Bond Term Sheet** (one row per instrument)

| column | values |
|---|---|
| instrument_id / isin / cusip | well-formed IDs |
| product | IRS, BASIS_SWAP, CDS, FIXED_BOND, FRN |
| trade_date / effective_date / maturity_date | effective ≈ trade+2d; tenor 1Y–30Y |
| notional, currency | currency-consistent magnitude |
| fixed_rate / coupon | 0.5–6% |
| float_index, spread_bps | SOFR/€STR/SONIA + spread −20 to +150 bps |
| fixed_daycount / float_daycount | 30/360, ACT/360, ACT/365F, ACT/ACT |
| pay_frequency | Annual, SemiAnnual, Quarterly |
| bus_day_convention | ModifiedFollowing |
| governing_law | English law / New York law |

**3. Positions & P&L** (one row per book×instrument×as-of date)

| column | values |
|---|---|
| as_of_date | EOD snapshot dates |
| book, instrument_id, currency | FKs |
| quantity / notional | position size |
| market_value (MtM) | mark × qty |
| unrealized_pnl / realized_pnl | ± , correlated to mkt moves |
| dv01 | rates: $ per 1bp (∝ notional×duration) |
| cs01 / delta / gamma / vega | credit / option greeks where relevant |
| desk_commentary | free text (sparse) |

**4. Counterparty / ISDA / CSA register** (one row per counterparty)

| column | values |
|---|---|
| counterparty_name | bank/fund names |
| lei | well-formed 20-char LEI |
| parent, country, sector | hierarchy / ISO country / GICS-ish |
| internal_rating | AAA…CCC (or 1–21 scale) |
| isda_version | ISDA 2002 / 1992 |
| agreement_date, governing_law | English/New York |
| csa_in_place | Y/N |
| threshold | 0 – 50M (asymmetric by rating) |
| minimum_transfer_amount (MTA) | 250k–500k (regulatory cap €500k) |
| independent_amount | 0 – % of notional |
| base_currency, eligible_collateral | USD/EUR; "Cash, US Treasuries, G7 govvies" |
| netting | Y/N; clause_text free text |

**5. Market reference / instrument static** (small lookup sheet): ticker, isin, cusip, asset_class,
sector, primary_exchange, currency, issuer_lei — gives joins and a place for tickers.

### Diversity injection techniques
- **Free text**: 20–40% of comment/commentary cells populated with templated + Faker text ("partial
  unwind ahead of FOMC", "novation to {cpty}", "fat-finger amended"). Vary length.
- **Missing values**: drop 5–15% of optional columns (spread, rating, comments) as blanks/`NaN`/`N/A`.
- **Multi-sheet workbooks** (openpyxl): one workbook = blotter + term sheets + positions, plus a couple
  of stand-alone files. Vary header casing/order across files (`Notional` vs `notional` vs `Nominal`),
  date formats (ISO vs `dd/mm/yyyy`), thousands separators — RAG must handle schema drift.
- **Correlated numerics** with numpy: MtM/PnL tied to notional & rate; DV01 ∝ notional×tenor; keep
  currency↔magnitude consistent (JPY notionals ~100× USD).

### Synthetic-data libraries
- **Faker** — broad providers; community `faker` finance helpers exist but are limited; good for
  names/dates/text. **mimesis** — similar, faster, has `Finance` provider.
- **python-stdnum** — the right tool for IDs: `stdnum.isin.is_valid/validate/calc_check_digit`,
  `stdnum.cusip`, `stdnum.lei`, `stdnum.figi`. Mint a body then compute the real check digit.
- **SDV** (`sdv-dev/SDV`) — learns joint distributions from a real seed: `GaussianCopulaSynthesizer`,
  `CTGANSynthesizer`, `TVAESynthesizer`; `HMASynthesizer` for multi-table relational with FKs. Uses
  Faker internally for anonymization. Use only if a real seed table is available; otherwise rules+numpy
  is more controllable for a demo corpus.

### Small REAL public samples (license-verified)

| Dataset | License | What / fields | How to get a SMALL sample |
|---|---|---|---|
| **SEC EDGAR Financial Statement Data Sets** | US-gov work → effectively public domain; datahub repackaging labels **ODC-PDDL-1.0**. Redistribution-safe. | One quarterly zip = 4 tab-delimited tables: `sub.txt` (submissions; PK `adsh` 20-char accession no.), `num.txt` (numeric XBRL facts), `tag.txt` (tags/labels), `pre.txt` (statement presentation/line items). | Landing: sec.gov/data-research/.../financial-statement-data-sets. Download one quarter (e.g. `2023q1.zip`); **SEC requires a declared `User-Agent` header**. Sub-sample a few hundred rows of `num`+`sub`, convert to `.xlsx`. |
| **FinQA** | **MIT** | JSON: `table` (financial table from S&P 500 10-K), `pre_text`, `post_text`, `qa` program. | `github.com/czyssrs/FinQA` → `dataset/*.json`; extract `table` arrays → `.csv`/`.xlsx`. |
| **ConvFinQA** | **MIT** | Same financial tables, multi-turn conversational QA (`pre_text`,`post_text`,`table`,`annotation`). 3,037/421/434 split. | `github.com/czyssrs/ConvFinQA` → `data/*.json`. |
| **CUAD v1** | **CC BY 4.0** (attribution required; NOT CC0) | 510 commercial contracts, 41 clause categories (governing law, term, license grant, etc.), extractive QA spans. Underlying contracts are from EDGAR (public). | `atticusprojectai.org/cuad` or HF `theatticusproject/cuad-qa`. Take a handful of contracts → clause-schedule table. Must credit the Atticus Project. |

**Recommendation for TabCL demo**: use **SEC EDGAR Financial Statement Data Sets** as the one real,
redistribution-safe sample (public-domain, tabular, easy to slice small and convert to `.xlsx`). Pair it
with the rules-based synthetic workbooks above for trading-floor realism. CUAD is the best *legal/clause*
table source but requires CC BY attribution if redistributed.

## Open questions / to verify
- Exact quarterly-zip download URL pattern and whether the SEC `User-Agent` policy blocks automated
  fetch in our env (the `.html`/`.pdf` doc pages return HTTP 403 to the fetch tool; confirm the zip
  under `files.sec.gov` is reachable with a UA header from the `tabcl` env).
- Whether to ship a tiny vendored slice of EDGAR data in-repo vs. a download script (size + license note).
- Confirm `python-stdnum` is installed in `tabcl` (else `pip install python-stdnum`); confirm it ships
  `lei` + `figi` modules in the pinned version.
- Final corpus sizing (files × rows × schema variants) for "diverse but fast to index" — coordinate with
  tabular-rag-expert and the canonical ontology field names.
- Whether to also mint FIGI/RIC/SEDOL for extra realism (FIGI = 12-char, has its own check digit in
  `stdnum.figi`).

## Sources
- [ISIN — Wikipedia](https://en.wikipedia.org/wiki/International_Securities_Identification_Number) — ISIN structure + Luhn check-digit rule.
- [CUSIP — Wikipedia](https://en.wikipedia.org/wiki/CUSIP) — 9-char structure + mod-10 double-add-double; special chars.
- [GLEIF — ISO 17442 LEI code structure](https://www.gleif.org/en/about-lei/iso-17442-the-lei-code-structure) — 20-char LEI layout + MOD 97-10 check digits.
- [LEI — Wikipedia](https://en.wikipedia.org/wiki/Legal_Entity_Identifier) — LEI segments, reserved `00`, valid check-digit range.
- [Day count convention — Wikipedia](https://en.wikipedia.org/wiki/Day_count_convention) — 30/360, ACT/360, ACT/365F, ACT/ACT usage.
- [ISDA 30/360 Day Count Conventions](https://www.isda.org/2008/12/22/30-360-day-count-conventions/) — authoritative day-count source.
- [Credit Support Annex — Wikipedia](https://en.wikipedia.org/wiki/Credit_Support_Annex) — CSA Para-13 terms, eligible collateral, haircuts.
- [Jolly Contrarian — Independent Amount/Threshold/MTA](https://jollycontrarian.com/index.php/Independent_Amount,_Threshold_and_Minimum_Transfer_Amount_-_CSA_Provision) — definitions of the negotiated CSA amounts.
- [SDV (GitHub)](https://github.com/sdv-dev/SDV) — synthesizers (GaussianCopula/CTGAN/TVAE/HMA) for tabular + multi-table.
- [python-stdnum cusip.py](https://github.com/arthurdejong/python-stdnum/blob/master/stdnum/cusip.py) — reference impl for valid-ID generation/validation.
- [SEC Financial Statement Data Sets](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets) — sub/num/tag/pre tables; public-domain US-gov data.
- [FinQA (GitHub)](https://github.com/czyssrs/FinQA) — MIT-licensed financial QA tables.
- [ConvFinQA (GitHub)](https://github.com/czyssrs/ConvFinQA) — MIT-licensed conversational financial tables.
- [CUAD on Hugging Face](https://huggingface.co/datasets/theatticusproject/cuad-qa) — license field confirms CC BY 4.0; 41 clause categories.
- [Atticus Project — CUAD](https://www.atticusprojectai.org/cuad/) — official CUAD page + CC BY 4.0 statement.
