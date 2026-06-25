# GLEIF LEI register onboarded as a real sample (verified live 2026-06-25)

**Confidence:** high (every fact below verified against the live GLEIF API today).

## What was built
- `scripts/fetch_gleif.py` — re-runnable, resilient fetcher (retry/backoff, `--pages`,
  `--page-size`, `--max-rows`, `--sort`, `--jurisdictions`, `--sleep`).
- `data/gleif/entity_register.csv` + `.xlsx` (sheet **`EntityRegister`**) — **500 rows, 11 cols**, 54/46 KB.
- `data/gleif/README.md` — source/license/schema/reproduce.

## Sources
- API: `https://api.gleif.org/api/v1/lei-records` (JSON:API, open / no auth).
- Open-data terms: https://www.gleif.org/en/about/open-data ; Golden Copy:
  https://www.gleif.org/en/lei-data/gleif-golden-copy/download-the-golden-copy ; AWS mirror
  https://registry.opendata.aws/lei/ .

## Verified API mechanics (these bit me — record them)
- **Record shape:** `data[].id` == the 20-char LEI. Fields live under `attributes`:
  `entity.legalName.name`, `entity.jurisdiction` (ISO country *or* subdivision e.g. `US-DE`, `GB-SCT`),
  `entity.legalForm.{id,other}` (ELF code e.g. `8888`,`TXVC`), `entity.status` (`ACTIVE`/`INACTIVE`/`NULL`
  sentinel), `entity.{legalAddress,headquartersAddress}.country`, `registration.status`
  (`ISSUED`/`LAPSED`/`RETIRED`/`DUPLICATE`/`ANNULLED`), `registration.initialRegistrationDate` &
  `nextRenewalDate` (ISO **datetimes** — truncate to 10 chars for a clean date).
- **Parent LEI is NOT inline.** `relationships.direct-parent.links` carries either
  `reporting-exception` (no parent) OR `{lei-record, relationship-record}` whose URLs contain the *child*
  LEI and point to a sub-resource. To get the parent's LEI value you must GET the `lei-record` link →
  `data.id`. Only ~1-13% of records report a direct parent, so resolving them costs only a few extra calls.
  In the 500-row slice: **66 rows have a parent_lei** (resolve-and-cache; degrade to blank on error).
- **Deep pagination is capped:** `page[number]*page[size]` must be ≲ 10,000 or the API 400s
  (`page 3000` etc. → HTTP 400). So you cannot stride to arbitrary-deep pages.
- **Sort options are whitelisted.** `sort=entity.legalName.name`, `sort=id` → 400 "not allowed".
  **`sort=lei` IS allowed** and is the useful one: the LEI string is uncorrelated with age, so it spreads
  `registration_date` across 2012…today and mixes registration statuses. `sort=registration.initialRegistrationDate`
  collapses to one year; default (no sort) returns only just-registered ACTIVE/ISSUED rows.
- **Jurisdiction clustering trap:** with `sort=lei`, *consecutive* pages from page 1 cluster by
  jurisdiction (page 1 ≈ 70% NG; pages 25/50 = all SK; 75/99 = DK/NO). Naive paging → near-single-jurisdiction
  sample. **Fix:** `filter[entity.jurisdiction]=<iso>&sort=lei` per a curated jurisdiction list → balanced
  jurisdictions AND date/status spread within each. The fetcher iterates 26 ISO jurisdictions × 20 rows.
- **License:** **CC0** — full redistribution, no attribution. (No MANIFEST attribution obligation.)

## Resulting slice (seed of 2026-06-25 pull)
- 500 distinct LEIs / 500 distinct legal names (deduped on both → unambiguous entity-attribute lookup).
- **40 distinct jurisdiction codes**; reg-status ISSUED 266 / LAPSED 175 / RETIRED 55 / DUPLICATE 4;
  entity-status ACTIVE 441 / INACTIVE 54 / blank 5; registration years span 2012–2026.
- Only blanks by design: `parent_lei` (434) and the rare `entity_status` NULL sentinel (5).

## Ontology / coordination notes (for tabular-rag-expert)
- This is a **6th real/standalone table family**: an entity register keyed by `lei`, parallel to the synthetic
  counterparty/ISDA register. Canonical fields it contributes: `lei`, `legal_name`, `jurisdiction`,
  `legal_form`, `entity_status`, `registration_status`, `headquarters_country`, `legal_address_country`,
  `parent_lei`, `registration_date`, `next_renewal_date`. `jurisdiction`/`parent_lei` enable
  "entities incorporated in {X}" and "direct parent of {entity}" queries against real data.
- `jurisdiction` mixes ISO-3166-1 and -3166-2 (country vs subdivision) — RAG normalization should treat
  `US-DE`/`GB-SCT` as subdivisions of `US`/`GB` when filtering by country.
- Not yet wired into `data/MANIFEST.md` / `gen_manifest_md.py` (those scan synthetic + real_sample only).
  Recommend a follow-up to teach the manifest generator about `data/gleif/`.
