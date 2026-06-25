# Finance jargon glossary

> **Usage: test-only — never train/finetune.** Real, openly-licensed data for
> *evaluation only* (mirrors the locked intent: no training on real held-out data).

Tabular finance/trading jargon for the TabCL corpus. Two tables:

1. **`cftc_glossary.csv` / `cftc_glossary.xlsx`** — the PRIMARY source for
   definitional jargon QA. The full CFTC Glossary parsed to a clean
   term/definition table.
2. **`slang_map.csv`** — a small, hand-authored trader/banking slang &
   abbreviation map (phrasing-injection aid + retail/desk lingo QA).

Fetched / authored: **2026-06-25**.

---

## 1. CFTC Glossary (`cftc_glossary.{csv,xlsx}`)

- **Source:** CFTC Glossary — "A Guide to the Language of the Futures Industry".
- **URL:** https://www.cftc.gov/LearnAndProtect/EducationCenter/CFTCGlossary/index.htm
- **License:** **U.S. Government work → public domain** (17 U.S.C. § 105).
  Redistribution-safe. Courteous attribution to the U.S. Commodity Futures
  Trading Commission (CFTC) is retained in the `source` column.
- **Columns (in order):** `term`, `definition`, `source` (constant
  `"CFTC Glossary"`).
- **xlsx sheet name:** `cftc_glossary`.
- **Rows:** 691 unique terms (definitions kept verbatim, HTML stripped /
  entities unescaped; cross-reference links flattened to their visible text).
  Terms are unique; empty definitions and definitions shorter than ~20
  characters are dropped.
- **Re-fetch:** `python scripts/fetch_cftc_glossary.py --out data/glossary`
  (Python stdlib + pandas only; bs4/lxml not required). Fully offline once
  generated.

## 2. Slang map (`slang_map.csv`)

- **Source:** hand-authored for TabCL (NOT scraped). Slang terms and
  abbreviations are not themselves copyrightable; the meanings are written from
  scratch and kept short and accurate.
- **License:** dedicated to the public domain under
  **[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)**.
- **Columns (in order):** `slang`, `meaning`, `register` — where `register` is
  one of `desk` (trading-floor jargon), `retail` (retail/meme-trader slang), or
  `abbrev` (professional acronym/shorthand).
- **Rows:** 60 (24 abbrev, 24 desk, 12 retail). Each `slang` is unique.
- Examples: `bps`, `DV01`, `MtM`, `IRS`, `CSA`, `RFQ`, `EFP`, `axe`, `the bid`,
  `lifting the offer`, `contango`, `backwardation`, `gamma`; plus retail terms
  `stonk`, `tendies`, `diamond hands`, `bagholder`, `HODL`, `YOLO`.

---

## Provenance / regeneration

| File | Produced by | License |
|---|---|---|
| `cftc_glossary.csv` / `.xlsx` | `scripts/fetch_cftc_glossary.py` | Public domain (US-gov, 17 U.S.C. §105) |
| `slang_map.csv` | hand-authored | CC0 1.0 |

Both tables are redistribution-clean. The CFTC glossary is regenerable from the
public URL above; the slang map is authored content checked into the repo.
