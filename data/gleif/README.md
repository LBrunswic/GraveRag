# Real sample — GLEIF LEI legal-entity register

A small, license-clean slice of **real** legal entities (one row per LEI), paired
with the synthetic trading-floor corpus in `data/synthetic/`. It upgrades the
**counterparty / ISDA register** family with genuine LEIs, legal names,
jurisdictions, legal forms, statuses, and a few real parent relationships.

> **Usage: test-only — never train/finetune.** Real, openly-licensed data for
> *evaluation only* (mirrors the locked intent: no training on real held-out data).

## Source

- **Dataset:** GLEIF (Global Legal Entity Identifier Foundation) LEI register
- **Landing page:** https://www.gleif.org/en/about/open-data
- **API used:** https://api.gleif.org/api/v1/lei-records (JSON:API, open / no auth)
- **Golden Copy (NOT downloaded here):** https://www.gleif.org/en/lei-data/gleif-golden-copy/download-the-golden-copy
  (multi-GB) — AWS Open Data mirror: https://registry.opendata.aws/lei/
- **Fetched:** 2026-06-25 with the descriptive `User-Agent`: `TabCL demo leo@brunswic.fr`

We do **not** download the multi-GB Golden Copy. The fetch script pulls a few
hundred records from the live API and flattens each nested `lei-record` to one
clean row.

## License

**CC0 1.0 — public-domain dedication.** GLEIF publishes all LEI data as "a free,
open public good"; full redistribution is allowed and **no attribution is
required** (the AWS Open Data registry entry for the LEI Golden Copy confirms
CC0). Redistribution-safe.

## Files

| File | Rows | Cols | Sheet | Description |
|---|---|---|---|---|
| `entity_register.csv` / `.xlsx` | 500 | 11 | `EntityRegister` | One row per LEI: identifier, legal name, jurisdiction, legal form, entity/registration status, HQ & legal-address country, direct-parent LEI, registration & next-renewal dates. |

### Columns (in order)

| Column | Source field (JSON:API path under `data[].attributes`) | Notes |
|---|---|---|
| `lei` | `data[].id` (== `attributes.lei`) | 20-char ISO 17442 LEI; primary key. |
| `legal_name` | `entity.legalName.name` | Distinct per row (de-duplicated). |
| `jurisdiction` | `entity.jurisdiction` | ISO 3166 country or subdivision (e.g. `US`, `US-DE`, `GB-SCT`). |
| `legal_form` | `entity.legalForm.id` (else `.other`) | ELF code (e.g. `8888`, `TXVC`). |
| `entity_status` | `entity.status` | `ACTIVE` / `INACTIVE` (the GLEIF `NULL` sentinel is written as blank). |
| `registration_status` | `registration.status` | `ISSUED` / `LAPSED` / `RETIRED` / `DUPLICATE` / `ANNULLED`. |
| `headquarters_country` | `entity.headquartersAddress.country` | ISO 3166 country. |
| `legal_address_country` | `entity.legalAddress.country` | ISO 3166 country. |
| `parent_lei` | `relationships.direct-parent` (resolved) | Direct-parent LEI; **blank** when none is reported (most rows). |
| `registration_date` | `registration.initialRegistrationDate` | ISO date (`YYYY-MM-DD`, truncated from the datetime). |
| `next_renewal_date` | `registration.nextRenewalDate` | ISO date (`YYYY-MM-DD`). |

`parent_lei`: the lei-records payload only links to the parent sub-resource (not
the value), so for the ~13% of rows reporting a direct parent the script makes one
extra GET to resolve the parent's LEI; the rest are blank. In this slice **66 of
500 rows** carry a parent LEI.

## How this slice was built (diversity notes)

The API caps deep pagination (offset `page * page_size` must be ≲ 10,000), and
`sort=lei` clusters records by jurisdiction, so naively paging from page 1 yields
a lopsided, near-single-jurisdiction sample. Instead the script iterates a curated
list of ISO jurisdictions and pulls a balanced slice of each with
`filter[entity.jurisdiction]=<iso>&sort=lei`. Sorting by the (age-uncorrelated)
LEI string also spreads `registration_date` across **2012…2026** and mixes
`registration_status` (ISSUED/LAPSED/RETIRED/DUPLICATE) and `entity_status`
(ACTIVE/INACTIVE) — instead of the API's default order, which returns only
just-registered ACTIVE/ISSUED rows. This slice spans **40 distinct jurisdiction
codes**. Pass `--jurisdictions ""` to fall back to plain paginate-from-page-1.

## Reproduce

```
python scripts/fetch_gleif.py --out data/gleif
# deeper / different size:
python scripts/fetch_gleif.py --out data/gleif --pages 2 --page-size 24
# plain paginate-from-page-1 (unbalanced, but matches the bare API URL):
python scripts/fetch_gleif.py --out data/gleif --jurisdictions "" --pages 4 --page-size 120
```

Output is regenerated from the live API, so exact rows may drift as the register
updates; the schema, column order, and diversity strategy are stable.
