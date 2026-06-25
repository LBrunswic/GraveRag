---
date: 2026-06-25
topic: Finance jargon glossary onboarded — CFTC Glossary (public domain) + hand-authored CC0 slang map
confidence: high
---

# Finance jargon GLOSSARY onboarded (CFTC + slang map)

Onboarded a definitional-jargon dataset family under **`data/glossary/`** — the QA source for
definitional jargon questions and a phrasing-injection aid. This realises candidate **B3 (CFTC Glossary,
public domain)** + **B5 (retail slang, hand-authored CC0)** from the 2026-06-25 corpus-expansion entry.

## Deliverables (exact)
- `scripts/fetch_cftc_glossary.py` — re-runnable scraper/parser (house style: writes BOTH `.csv` + `.xlsx`,
  descriptive `User-Agent`, retry/backoff). **No bs4/lxml in the `tabcl` env** → parses with **stdlib
  `urllib` + `re` + `html.unescape`** only. Flags: `--url --out --stem --min-def-len --html-cache`.
- `data/glossary/cftc_glossary.csv` + `cftc_glossary.xlsx` — PRIMARY QA source.
- `data/glossary/slang_map.csv` — hand-authored trader/banking slang.
- `data/glossary/README.md` — sources, licenses, fetched date 2026-06-25.

## Schemas (for ontology registration)
- **cftc_glossary** — columns (in order): `term`, `definition`, `source` (constant `"CFTC Glossary"`).
  xlsx **sheet name = `cftc_glossary`**. **691 unique terms**, def len 20/176/1701 (min/median/max), 0 empty.
- **slang_map** — columns (in order): `slang`, `meaning`, `register` ∈ {`desk`,`retail`,`abbrev`}.
  **60 rows** (24 abbrev, 24 desk, 12 retail), each `slang` unique.

## Source / parse notes
- CFTC Glossary lives on **one HTML page** (no A–Z sub-pages); each entry is a very regular block
  `<div class="title"><a id=..>TERM</a></div><div class="glossary_entry_content">DEF</div>`. Parser regex:
  `<div class="title">(.*?)</div>\s*<div class="glossary_entry_content">(.*?)</div>` (re.S), then strip tags
  + unescape + collapse whitespace; cross-ref `<a>` popups flatten to visible text → definitions stay verbatim.
  URL is reachable with the same UA as EDGAR (`"TabCL demo leo@brunswic.fr"`); page is **not** 403'd. Raw
  page ≈ 401 KB → 732 title/content pairs → 691 kept after drop-empty + drop-<20-char + unique.
- **Count note:** 691 ≫ the 150–300 "aim" in the task. Kept the FULL glossary deliberately (all unique,
  all verbatim, all public domain; truncation would arbitrarily drop valid terms). Cap via `--min-def-len`
  or a head() if a smaller table is ever wanted.

## License (both redistribution-clean)
- **CFTC Glossary = U.S.-government work → public domain (17 U.S.C. §105).** Courteous CFTC attribution kept
  in the `source` column + README. Same basis as the EDGAR real sample.
- **slang_map = hand-authored, CC0 1.0.** Slang terms/abbreviations are not copyrightable; meanings written
  from scratch (NOT scraped — Investopedia/WSB corpora deliberately avoided).

## Hand-off / gaps
- Parent (PM/tabular-rag-expert) to **register the glossary as an ontology family** and wire it into QA
  generation (definitional jargon Q&A) + acronym expansion / phrasing injection in synthetic free-text.
- Glossary is **standalone term/definition** (not cross-referenced to the trade/term-sheet corpus) — purely a
  lexicon/QA source; not added to `data/MANIFEST.md` (MANIFEST counts the synthetic+EDGAR RAG corpus).
- Possible future: align `slang_map.slang` → canonical ontology terms (e.g. `IRS`→instrument_type,
  `notional`→notional, `CSA`→ISDA register) so acronym expansion feeds the generator.
