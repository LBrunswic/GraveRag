# S11 realism pass + corpus recount (and MANIFEST drift fix)

**Date:** 2026-06-23 (realism pass) / refreshed 2026-06-24 (audit finding D doc fix)
**Expert:** finance-data
**Confidence:** high — every number below recomputed from the on-disk `.xlsx` (no GPU; read from disk).
**Scope:** what S11 changed in `scripts/gen_synthetic_corpus.py`, the resulting corpus counts at
`--seed 42`, and the MANIFEST/KB staleness the audit flagged.

## Why this entry exists
Audit **finding D**: `data/MANIFEST.md` and this KB were stale versus the S11-regenerated corpus.
The `.xlsx` are correct; only the docs drifted. This entry pins the true numbers and records the
S11 realism changes so the KB matches the artifacts. (Docs corrected, corpus NOT regenerated.)

## S11 realism changes (generator)
1. **Desk ↔ instrument conditioning (the headline fix).** Blotter `book` is now set from
   `DESK_FOR_ITYPE[instrument_type]` (IRS/BASIS_SWAP→RATES, CDS→CREDIT, FX_SPOT/FX_FWD→FX, BOND→GOVT,
   EQUITY/OPTION→EQ, COMMOD_SWAP/COMMOD_FWD→COMMOD). Each instrument sits on exactly one desk, like a
   real floor. **Result: desk↔instrument coherence = 2340/2340 = 100%** (verified). Pre-S11 the book
   was sampled independently of the instrument (~17.6% coincidental match) — that behavior is gone.
2. **Product-coherent leg economics in term sheets.**
   - **CDS:** standardised *running coupon* (100/500 bps → 1.0/5.0 in `fixed_rate`) + a positive par
     spread (bps) + **no float index**. (Known wart: the running coupon lives in `fixed_rate`, and
     `coupon` is `NaN` for CDS — see backlog.)
   - **FRN:** *floating* coupon = float index + quoted discount margin; `fixed_rate` and `coupon` both
     `NaN`.
   - **FIXED_BOND:** a fixed `coupon` (= `fixed_rate`), no float index, no spread.
   - **IRS / BASIS_SWAP:** fixed leg rate in `fixed_rate` vs a floating index leg; `coupon` `NaN`.
3. **COMMOD desk populated.** COMMOD asset class + COMMOD_SWAP/COMMOD_FWD instrument types, commodity
   root symbols (CL/BRN/NG/GC/SI/XAU…), and a COMMOD positions pool, so the COMMOD book is no longer
   empty.
4. **New EUR fixed-bond cohort.** 6 guaranteed EUR FIXED_BOND term sheets with notional >10M (12–80M),
   keeping "EUR fixed bonds over 10M" robustly answerable. (The original 14-row USD-IRS-2027-50M+ cohort
   is unchanged.) → term-sheet master grew 234 → **240**.
5. **SEDOL → GB-ISIN minting.** `mint_sedol` (leading consonant + 5 no-vowel chars + `stdnum.gb.sedol`
   check) and `mint_gb_isin` (`sedol.to_isin` = `GB00`+SEDOL+Luhn) now feed GBP-currency instruments and
   term sheets. **170 GB-ISIN occurrences (50 distinct) in the corpus**, all valid.

## True corpus counts at `--seed 42` (recomputed from disk, 2026-06-24)
- **Synthetic: 22 workbooks / 34 sheets / 4,916 rows / ~617 KB.** Real EDGAR: 2,576 rows / ~510 KB.
  **Grand total 7,492 rows.** Framing used in README/report/MANIFEST: **24 files** (22 synthetic + 2
  real `.xlsx`) / **36 tables** (34 sheets + 2 EDGAR).
- **`--n-workbooks 24` floors to 22.** `build_plan` allocates by family ratios that `int()`-floor:
  desk-blotter `max(8,int(24*0.45))=10`, term-sheet `max(3,int(24*0.16))=3`, positions
  `max(3,int(24*0.16))=3`, + fixed 2 counterparty + 2 market-ref + 2 trade-pack = **22**. The CLI arg
  is a target, not the literal file count.
- **Per-file recount fix:** `term_sheets_01/02/03` are **80 rows each** (the stale MANIFEST said 78).
  All 34 sheets matched `_manifest.json` with **0 mismatches**.
- **ID universe (occurrences; all pass `is_valid`):** ISIN **963** (254 distinct), CUSIP **887** (201),
  LEI **2698** (42 distinct counterparties), FIGI **152** (122 distinct), of which GB-ISIN **170** (50
  distinct). (Pre-S11 totals were ISIN 1085 / CUSIP 996 / LEI 2732 / FIGI 153 — changed by the new
  product/desk mix and the EUR/SEDOL additions.)
- **Canonical query** "USD interest-rate swaps maturing 2027, notional >50M": **24 term-sheet + 80
  blotter** rows (was 16 + 99 pre-S11). Matched literally on `product`/`instrument_type == "IRS"`,
  `currency == "USD"`, maturity year 2027 (parsed across native/ISO/eu/us/`DD-Mon-YYYY` formats),
  notional >50e6 (comma-string aware).

## What I changed (docs only; no corpus regen)
- **`data/MANIFEST.md`** regenerated — every number now correct: 22 workbooks, 34 sheets, 4,916 synthetic
  rows, 7,492 grand total, term_sheets 80, the 24-files/36-tables framing, the `--n-workbooks 24→22`
  floor note, and a license line (minted **FIGI = MIT/public-good**, OpenFIGI; GB-ISINs embed real
  minted **SEDOLs**; ID *algorithms* open, mapping DBs are what's licensed, all IDs synthetic).
- **`scripts/gen_manifest_md.py`** (new) — regenerates `MANIFEST.md` by recomputing structure from
  `_manifest.json` + an xlsx scan (IDs, canonical query, sizes). Asserts 100% ID validity. **Run after
  any corpus regen** so the doc can't drift again.

## Open realism gaps (backlog — recorded, not fixed)
1. **Thin legal text** — only short CSA clause snippets; no CUAD clause sample vendored (a small CUAD
   CC BY 4.0 slice, crediting The Atticus Project, would add real long-form legal language).
2. **No FX positions** — FX appears in the blotter but not in the positions/P&L family (positions pool =
   term-sheet + COMMOD instruments only).
3. **CDS running coupon stored in `fixed_rate`, not `coupon`** — `coupon` is `NaN` for CDS; downstream
   consumers keying on `coupon` will miss the premium leg.

## Sources / verification
- `scripts/gen_synthetic_corpus.py` (S11 generator: `DESK_FOR_ITYPE`, `build_term_sheets`, `mint_sedol`/
  `mint_gb_isin`, `build_plan`), `data/synthetic/_manifest.json`, and the 22 `.xlsx` + 2 EDGAR `.xlsx`
  read directly. Validation via `python-stdnum` (`isin`/`cusip`/`figi`/`lei`/`gb.sedol`) in the `tabcl`
  env.
