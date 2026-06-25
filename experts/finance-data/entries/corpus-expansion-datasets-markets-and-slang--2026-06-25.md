---
topic: Corpus-expansion candidate datasets — trading-floor markets/reference data + banking/trading slang & jargon
expert: finance-data-expert
date: 2026-06-25
sources:
  - https://www.gleif.org/en/lei-data/gleif-golden-copy/download-the-golden-copy
  - https://www.gleif.org/en/about/open-data
  - https://registry.opendata.aws/lei/
  - https://www.gleif.org/en/lei-data/lei-mapping/download-isin-to-lei-relationship-files
  - https://pddata.dtcc.com/
  - https://kgc0418-tdw-data-0.s3.amazonaws.com/gtr/static/gtr/docs/RT_PPD_quick_ref_guide.pdf
  - https://github.com/ammop/PPD
  - https://www.cftc.gov/MarketReports/SwapsReports/index.htm
  - https://www.fpml.org/spec/fpml-4-2-11-tr-5/html/fpml-4-2-examples.html
  - https://www.fpml.org/the_standard/fpml-public-license/
  - https://github.com/FIXTradingCommunity/fix-orchestra
  - https://github.com/quickfix/quickfix/blob/master/spec/FIX44.xml
  - https://data.lobsterdata.com/info/WhatIsLOBSTER.php
  - https://github.com/JerBouma/FinanceDatabase
  - https://www.openfigi.com/about/faq
  - https://archive.org/details/2011_04_02_enron_email_dataset
  - https://en.wikipedia.org/wiki/Enron_Corpus
  - https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news
  - https://www.cftc.gov/LearnAndProtect/EducationCenter/CFTCGlossary/index.htm
  - https://github.com/sohomghosh/FinRAD_Financial_Readability_Assessment_Dataset
confidence: high
---

# Corpus-expansion candidates: markets/reference data + banking/trading slang & jargon

Web-verified 2026-06-25. Goal: EXPAND the existing redistribution-clean corpus (5 synthetic families +
SEC EDGAR real sample) with NEW openly-licensed datasets. Two buckets requested: (A) trading-floor markets
transactional/reference data; (B) banking/trading slang, jargon, abbreviation, and chat resources to inject
realistic desk lingo into free-text comments and QA questions. Family map = our 5 families
{blotter, term_sheet, positions, counterparty/ISDA, instrument-static} + {free-text/slang enrichment} +
{QA gold-answer source}.

## BUCKET A — markets transactional & reference data

### A1. GLEIF LEI Golden Copy (Level 1 + Level 2 relationship records) — TOP PICK
- URL: https://www.gleif.org/en/lei-data/gleif-golden-copy/download-the-golden-copy ; AWS mirror
  https://registry.opendata.aws/lei/
- License: **CC0** (GLEIF "all LEI data is a free, open public good"; AWS Open Data registry confirms CC0).
  Full redistribution allowed, **no attribution required**.
- Size/format: ~2.7M active LEIs; published 3×/day as CDF zips in **XML, CSV, and JSON**; daily delta files.
  Level 1 = LEI, legal name, legal/HQ address, jurisdiction (ISO 3166), registration status, entity category,
  managing LOU. Level 2 = direct/ultimate parent relationships.
- Contributes: **counterparty/ISDA register** — replace/augment our synthetic counterparties with *real* LEIs,
  legal names, jurisdictions, parent hierarchies. Makes "counterparties incorporated in {jurisdiction}" and
  "ultimate parent of {entity}" queries answerable against real reference data.
- Slang/jargon: no.
- Offline fetch: easy — one CC0 zip; slice a few hundred records to CSV/XLSX, fully cacheable offline.
- Fit: **5/5** — real, CC0, tabular, directly fills a current family with zero license risk.

### A2. GLEIF ISIN-to-LEI relationship files
- URL: https://www.gleif.org/en/lei-data/lei-mapping/download-isin-to-lei-relationship-files
- License: **CC0** (same GLEIF open-data terms).
- Size/format: daily CSV of `ISIN,LEI` pairs (millions of rows; NNA-contributed). Pure crosswalk.
- Contributes: **instrument-static ↔ counterparty** join key — link real instruments (by ISIN) to real
  issuer LEIs, enabling join-style "all instruments issued by {entity}" queries.
- Slang/jargon: no. Offline: easy (one CC0 CSV, slice small). Fit: **4/5** — crosswalk, not a standalone table,
  but a clean CC0 join that ties A1 to instrument-static.

### A3. DTCC Public Price Dissemination (PPD) — real OTC-swap transaction tape — TOP PICK
- URL: https://pddata.dtcc.com/ (CFTC dashboard `/ppd/cftcdashboard`; CSV files on S3 bucket
  `kgc0418-tdw-data-0.s3.amazonaws.com`, e.g. `…/cftc/eod/CFTC_CUMULATIVE_RATES_YYYY_MM_DD.zip`).
  Downloader reference: https://github.com/ammop/PPD ; field layout in the PPD Quick Reference Guide
  (`…/gtr/static/gtr/docs/RT_PPD_quick_ref_guide.pdf`).
- License: **no explicit reuse license** — this is *government-mandated public disclosure* under CFTC Part 43
  (real-time public reporting) and SEC Reg SBSR; DTCC disseminates it "freely available to the public." Treat
  as effectively public/regulatory data; **attribute DTCC/CFTC** and note notional/size capping. (LICENSE TRAP:
  not a named open license — see traps below. Vendor only a tiny slice and cite the regulatory basis.)
- Size/format: daily **cumulative CSV per asset class** (RATES, CREDIT, EQUITIES, FX/FOREX, COMMODITIES) ×
  jurisdiction (CFTC US, SEC US, CA Canada). Real columns incl. Dissemination ID, Action/event type, Event
  timestamp, Cleared flag, Asset class, Product/UPI, Notional amount (capped above thresholds), Notional
  currency, Effective/Expiration (maturity) dates, Fixed rate / spread, Floating index, Settlement currency.
- Contributes: **blotter** (one row per disseminated trade, real timestamps/notionals/directions) **and
  term_sheet** (real swap leg economics: tenor, fixed rate, float index, day-count-style fields). This is the
  single most realistic *real* trade-tape source for our blotter/term-sheet families.
- Slang/jargon: no (codes, not prose). Offline: moderate — pick one date's RATES + CREDIT cumulative zip,
  slice a few hundred rows to XLSX. Fit: **5/5** for realism; **4/5** net after the license-trap caveat.

### A4. CFTC Weekly Swaps Report
- URL: https://www.cftc.gov/MarketReports/SwapsReports/index.htm
- License: **US-government work → public domain** (redistribution-safe; courtesy attribution).
- Size/format: weekly aggregated tables (gross notional outstanding, transactions by asset class/currency/
  tenor) as CSV/XLS. **Aggregated, not row-level.**
- Contributes: **positions / aggregate-exposure** flavor; a real "market totals" sheet. Fit: **3/5** — public
  domain and easy, but aggregated (no per-trade granularity), so less diverse than A3.

### A5. FpML example library (ISDA) — real trade-confirmation structure
- URL: https://www.fpml.org/ (examples per version, e.g.
  https://www.fpml.org/spec/fpml-4-2-11-tr-5/html/fpml-4-2-examples.html ; current 5.x examples via fpml.org).
- License: **FpML Public License** — permissive, Mozilla/W3C-style: may use FpML specs in a "Larger Work" and
  redistribute, provided you don't misuse the "FpML" name or falsely imply ISDA endorsement; retain copyright
  notice ("© 1999–… ISDA"). Redistribution of a small set of example XMLs is permitted.
- Size/format: ~28+ example **XML** trade confirmations per version — vanilla IRS, swaptions, caps/floors, FRAs,
  single-name & index CDS, tranches, FX spot/forward/swap/options (barrier/digital/avg-rate), equity options &
  swaps, inflation swaps. Each ≈ a real confirmation.
- Contributes: **term_sheet** (parse XML → tabular term sheets with genuinely correct field structure) and a
  bit of **free-text** (party/confirmation narrative). Excellent ground truth for leg economics + day-count.
- Slang/jargon: light (FpML element names = formal jargon). Offline: easy (small XMLs; parse with lxml). Fit:
  **4/5** — permissive, authoritative product structure; needs an XML→table flattening step.

### A6. FIX Orchestra / QuickFIX data dictionaries (+ sample FIX messages)
- URL: https://github.com/FIXTradingCommunity/fix-orchestra (Apache-2.0 tools/specs) ;
  https://github.com/quickfix/quickfix/blob/master/spec/FIX44.xml (QuickFIX spec XMLs).
- License: **Apache-2.0** (FIX Orchestra tools) / QuickFIX (the engine is sublicensed; the spec XMLs ship with
  the OSS repo). Redistribution-safe with notice.
- Size/format: machine-readable XML dictionaries — every FIX **field (tag) + enum value** (MsgType, OrdType,
  Side, TimeInForce, ExecType, etc.); plus sample raw FIX messages (pipe/SOH-delimited tag=value).
- Contributes: **instrument-static / blotter** (a FIX-tag reference sheet; flatten a sample order/exec log into
  a blotter) **AND free-text/slang** (the enum *labels* are desk jargon — see B-bucket cross-ref). 
- Slang/jargon: **yes** — FIX vocabulary (NewOrderSingle, IOC/FOK/GTC, Pegged, Iceberg…) is core desk lingo.
  Offline: easy (clone repo / single XML). Fit: **4/5** for jargon, **3/5** as a tabular family.

### A7. LOBSTER sample limit-order-book data
- URL: https://data.lobsterdata.com/ (free sample for AAPL, AMZN, GOOG, INTC, MSFT).
- License: **free academic sample**; underlying is Nasdaq Historical TotalView-ITCH (Nasdaq-licensed).
  (LICENSE TRAP: redistribution of the sample is not clearly granted — *link, don't vendor*.)
- Size/format: paired **CSV** "message" (event log: time, type, order id, size, price, direction) + "orderbook"
  (L1–Ln bid/ask px+size) files, nanosecond timestamps.
- Contributes: market-microstructure realism; the message file resembles an **order/event blotter stream**.
  Fit: **3/5** — high realism but off-core-family and license-ambiguous; reference link only.

### A8. JerBouma FinanceDatabase — real instrument-static reference — TOP PICK
- URL: https://github.com/JerBouma/FinanceDatabase
- License: **MIT** (redistribution with attribution; "always completely free", sourced from public data only).
- Size/format: **300k+ symbols** in CSV: equities (160k), ETFs, funds, indices, currencies, crypto, money
  markets. Columns: symbol, name, currency, sector, industry-group, industry, exchange, market, country, city,
  website, market_cap, **ISIN, CUSIP, FIGI**.
- Contributes: **instrument-static / market-reference** — a real, MIT-licensed lookup table with tickers +
  sector/industry/country + real-format ISIN/CUSIP/FIGI. Directly upgrades our small synthetic market-ref sheet.
- Slang/jargon: no. Offline: easy (CSV via pip/GitHub; slice a few hundred rows). Fit: **5/5** — MIT, tabular,
  exactly our instrument-static schema with real identifiers.

### A9. OpenFIGI (search export + mapping API)
- URL: https://www.openfigi.com/ (FAQ: https://www.openfigi.com/about/faq).
- License: **MIT / public good** (FIGI itself; we already mint synthetic FIGIs → zero obligation).
- Size/format: **no bulk flat file**; Search page exports ≤5000 rows to CSV; mapping API 25k jobs/min. Returns
  FIGI + name + exchange/market-sector, but **will NOT return ISIN/CUSIP/SEDOL** (3rd-party redistribution
  restriction) — you may submit them as input only.
- Contributes: **instrument-static** FIGI enrichment. Fit: **3/5** — we already cover FIGI; A8 is the better
  one-stop real reference table. Keep as a FIGI sanity/lookup source.

## BUCKET B — banking/trading slang, jargon, abbreviations, chat

### B1. Enron Email Corpus — TOP PICK for desk-chat tone
- URL: https://www.cs.cmu.edu/~enron/ ; mirror https://archive.org/details/2011_04_02_enron_email_dataset ;
  HF mirrors (e.g. corbt/enron-emails). Background: https://en.wikipedia.org/wiki/Enron_Corpus
- License: **public domain** — released into the public domain by FERC after its investigation; widely
  redistributed (Library of Congress, CMU, Internet Archive, HF) for research. Redistribution-safe.
- Size/format: ~500k emails / ~150 employees; available as raw maildir, **CSV**, and TXT. Enron had a large
  **energy-trading desk**, so the corpus carries genuine informal trading-desk/commercial chatter and jargon.
- Contributes: **free-text/slang enrichment** — mine realistic informal phrasings ("get me out of that
  position", "rolled the Q1", deal/desk shorthand) to seed our blotter `comments` / desk_commentary fields and
  to phrase QA questions in trader voice. Also a **QA gold-answer source** for retrieval-over-text questions.
- Slang/jargon: **yes** — real workplace + energy-trading-desk informal language (not pure rates/credit desk).
- Offline: easy (CSV mirror; sample a few hundred message bodies). Fit: **5/5** for tone; the one large,
  clean, public-domain "chat" corpus. (Note: energy/commercial email, not literal Bloomberg-chat transcripts.)

### B2. Financial PhraseBank (Malo et al. 2014)
- URL: original paper dataset; Kaggle mirror
  https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news
- License: **nuanced** — Kaggle mirror is tagged **CC0**; the *original* Malo et al. release is a
  research/academic-use license ("Sentences_AllAgree" etc.). (LICENSE TRAP: cite the CC0 Kaggle mirror if
  vendoring, and keep the sample small.)
- Size/format: 4,846 financial-news sentences with sentiment labels (positive/negative/neutral); CSV.
- Contributes: **free-text enrichment** (realistic financial-news/analyst phrasing for commentary fields) +
  **QA gold** (sentiment of desk commentary). Fit: **4/5** — clean prose, but financial-*news* register
  (more formal than desk slang); pair with B1 for informal tone.

### B3. CFTC Glossary / Futures Glossary (+ CME/regulatory glossaries)
- URL: https://www.cftc.gov/LearnAndProtect/EducationCenter/CFTCGlossary/index.htm
- License: **US-government work → public domain** (redistribution-safe). (CME glossary etc. are copyrighted —
  use the CFTC one.)
- Size/format: HTML A–Z glossary of futures/derivatives **terms + acronyms** (e.g. "Backwardation", "Contango",
  "EFP", "Initial Margin", "Notional"). Scrape → CSV term/definition.
- Contributes: **slang/jargon (formal)** lexicon + **QA gold** (term→definition). A controlled, public-domain
  acronym/jargon dictionary to (a) expand abbreviations in synthetic text and (b) author definitional QA.
- Slang/jargon: **yes** (formal industry jargon + acronyms, not retail slang). Offline: easy (one scrape).
  Fit: **4/5** — public domain, authoritative, directly usable as an abbreviation map.

### B4. FIX / FpML vocabularies as jargon source (cross-ref A5/A6)
- The FIX enum labels (MsgType, OrdType=Market/Limit/Stop, TimeInForce=IOC/FOK/GTC/GTD, Side=Buy/Sell/SellShort,
  ExecType, Iceberg/Pegged) and FpML element names are **institutional desk jargon** with permissive licenses
  (Apache-2.0 / FpML Public License). Contributes: **slang/jargon** vocabulary that is *exactly* trading-system
  lingo, license-clean. Fit: **4/5** as a jargon source (already counted under A5/A6).

### B5. WallStreetBets / retail-trader slang
- URL: lexicon is folklore (stonk, tendies, diamond hands, HODL, YOLO, bagholder, to-the-moon); post datasets
  via Pushshift / Kaggle WSB dumps (mixed/unclear license, Reddit ToS issues).
- License: **the slang TERMS themselves are not copyrightable**; the scraped post *corpora* have unclear/
  restrictive provenance. (LICENSE TRAP: do NOT vendor a scraped WSB corpus — instead hand-author a tiny CC0
  glossary of the public-domain terms.)
- Contributes: **free-text/slang enrichment** with *retail/meme* register (complements B1's professional tone).
  Fit: **3/5** — useful flavor, but build our own small CC0 term list rather than ingest a scraped dataset.

### B6. FinRAD — financial-term definitions
- URL: https://github.com/sohomghosh/FinRAD_Financial_Readability_Assessment_Dataset
- License: **CC BY-NC-SA 4.0** — **NonCommercial + ShareAlike**, and many rows are **Investopedia-sourced**.
  (LICENSE TRAP: NC clause + viral ShareAlike + third-party (Investopedia) source make this *unsuitable* for a
  permissive redistributable corpus. Prefer B3/B1.)
- Size/format: 13k+ term→definition rows + readability labels; CSV samples (500/1500) on GitHub, full via HF +
  request form. Contributes: term/definition + QA gold *if* license allowed. Fit: **2/5** (license-blocked for
  our redistribution goal; listed mainly to flag the trap). Government-sourced subset (Fed/St-Louis) could be
  cherry-picked, but cleaner to just use B3.

## LICENSE TRAPS (call-outs)
- **Investopedia** itself = fully copyrighted, **not open** — never scrape/vendor; use CFTC glossary (B3) for a
  public-domain jargon dictionary instead.
- **FinRAD (B6)** = CC BY-**NC**-SA + Investopedia-sourced rows → NonCommercial + ShareAlike + third-party src;
  unsuitable for a permissive corpus.
- **DTCC PPD (A3)** = no named license; it's regulatory public disclosure with **notional/size capping** — fine
  to use a tiny attributed slice, but don't claim it's "CC0"; cite CFTC Part 43 / SEC Reg SBSR basis.
- **LOBSTER (A7)** = free academic *sample* but derived from Nasdaq-licensed ITCH → redistribution unclear;
  link only, don't vendor.
- **OpenFIGI (A9)** = MIT for FIGI, but the API **will not return ISIN/CUSIP/SEDOL** (3rd-party restriction).
- **Financial PhraseBank (B2)** = original research-use license vs. Kaggle CC0 mirror — cite the CC0 mirror.
- **CME / vendor (Bloomberg, LSEG/Refinitiv) glossaries & RIC/SEDOL master DBs** = proprietary; only the
  *algorithms* (we already mint) and the GLEIF/FIGI open data are redistribution-clean.

## RANKED SHORTLIST (top 5)
1. **GLEIF LEI Golden Copy (A1)** — CC0, real LEIs/legal names/jurisdictions → upgrades counterparty/ISDA family.
2. **JerBouma FinanceDatabase (A8)** — MIT, 300k symbols w/ ISIN/CUSIP/FIGI → upgrades instrument-static family.
3. **Enron Email Corpus (B1)** — public domain, the one large clean desk-chat corpus → free-text/slang + QA gold.
4. **DTCC PPD swap tape (A3)** — real OTC-swap transactions → blotter + term_sheet (mind the no-license/cap caveat).
5. **CFTC Glossary (B3)** — public-domain jargon/acronym dictionary → slang map + definitional QA gold.
   (Runners-up: FpML examples A5 for real term-sheet structure; GLEIF ISIN-LEI A2 as the join key.)

## Recommended plan.md / corpus moves
- **Easiest high-value wins (all redistribution-clean):** vendor small slices of **A1 (GLEIF LEI, CC0)** and
  **A8 (FinanceDatabase, MIT)** as real `data/real_sample/` tables to back the counterparty and instrument-static
  families; add **B3 (CFTC glossary, public domain)** as a CSV jargon/abbreviation map the generator draws on to
  expand acronyms and seed free-text, plus a hand-authored CC0 retail-slang mini-glossary (B5 terms).
- **Medium effort, high realism:** add a tiny attributed **A3 (DTCC PPD)** swap-tape slice → real blotter/
  term-sheet rows; and parse a handful of **A5 (FpML)** example XMLs → correctly-structured term sheets.
- **Tone injection:** sample a few hundred **B1 (Enron)** message bodies to mine informal desk phrasings for
  `comments`/`desk_commentary` and to phrase QA in trader voice; optionally **B2** for analyst-register prose.
- **Coordinate with tabular-rag-expert:** new real columns (LEI legal-name/jurisdiction, FinanceDatabase
  sector/industry/exchange, PPD asset_class/UPI/notional-cap) must map to the canonical ontology so filters line
  up; add their header synonyms to the generator `SYNONYMS` map.

## Open questions / to verify before vendoring
- DTCC PPD: confirm the *current* S3 cumulative-file URL pattern + exact column header list from the live Quick
  Reference Guide (the `ammop/PPD` repo targets the CA dashboard; verify the CFTC/SEC endpoints still serve the
  same `…_CUMULATIVE_<ASSET>_<DATE>.zip` schema in 2026) and pin the attribution wording.
- FinanceDatabase: confirm pinned CSV release + that the ISIN/CUSIP/FIGI columns are populated densely enough to
  use as real identifiers (vs. mostly null) before relying on them.
- Financial PhraseBank: confirm the Kaggle mirror's CC0 tag is authoritative before vendoring any sentences.
- Enron: choose a clean CSV mirror and a small, PII-mild slice (the corpus contains real names/emails — keep the
  sample tiny and consider light redaction even though it's public domain).
