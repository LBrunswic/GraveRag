#!/usr/bin/env python
"""Fetch a SMALL, license-clean real sample of legal entities from the GLEIF LEI
register (one row per LEI) and write it to .csv / .xlsx.

SOURCE  : GLEIF (Global Legal Entity Identifier Foundation) — public LEI register.
API     : https://api.gleif.org/api/v1/lei-records   (JSON:API, open / no auth)
LICENSE : CC0 1.0 (public-domain dedication). GLEIF states all LEI data is "a free,
          open public good"; full redistribution allowed, NO attribution required.
          (AWS Open Data registry for the LEI Golden Copy confirms CC0.)

This does NOT download the multi-GB Golden Copy. It pulls a few hundred records
from the live API and flattens each nested ``lei-record`` to ONE clean row.

WHY A JURISDICTION-BALANCED SLICE (not just page 1..N):
    The API caps deep pagination at offset <= ~10,000 (page * page_size), and
    within that window ``sort=lei`` clusters records by jurisdiction (e.g. page 1
    is ~70% NG, other pages are all-SK or all-DK). Naively paging from page 1
    therefore yields a lopsided, near-single-jurisdiction sample. Jurisdiction is
    a marquee query dimension for this corpus ("entities incorporated in {X}"), so
    instead we iterate a curated list of jurisdictions and pull a balanced slice of
    each with ``filter[entity.jurisdiction]=<iso>&sort=lei``. ``sort=lei`` (the LEI
    string is uncorrelated with age) also spreads ``registration_date`` across
    2012..today and mixes ``registration_status`` (ISSUED/LAPSED/RETIRED/...),
    instead of the API's default order which returns only just-registered ACTIVE/
    ISSUED rows. Pass ``--jurisdictions ""`` to fall back to plain paging.

Columns (one row per LEI, in this order):
    lei, legal_name, jurisdiction, legal_form, entity_status,
    registration_status, headquarters_country, legal_address_country,
    parent_lei, registration_date, next_renewal_date

``parent_lei`` is the DIRECT parent's LEI. The lei-records payload only carries a
link to the parent sub-resource (not the value), so for the ~1-5% of records that
report a direct parent we make one extra GET to resolve it; the rest are blank.

Usage:
    python scripts/fetch_gleif.py --out data/gleif
    python scripts/fetch_gleif.py --out data/gleif --pages 2 --page-size 24
    # plain paginate-from-page-1 instead of the balanced fetch:
    python scripts/fetch_gleif.py --jurisdictions "" --pages 4 --page-size 120
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

USER_AGENT = "TabCL demo leo@brunswic.fr"
API = "https://api.gleif.org/api/v1/lei-records"
SHEET_NAME = "EntityRegister"

COLUMNS = [
    "lei", "legal_name", "jurisdiction", "legal_form", "entity_status",
    "registration_status", "headquarters_country", "legal_address_country",
    "parent_lei", "registration_date", "next_renewal_date",
]

# Curated ISO-3166 jurisdictions: major financial centres + geographic variety.
# GLEIF stores ``entity.jurisdiction`` as an ISO country (US) or subdivision
# (US-DE); filtering on the country code returns the country-level rows, which is
# plenty. Unknown/empty jurisdictions are skipped gracefully at runtime.
DEFAULT_JURISDICTIONS = [
    "US", "GB", "DE", "FR", "JP", "NL", "LU", "IE", "CH", "KY",
    "SG", "HK", "AU", "CA", "IT", "ES", "SE", "BE", "FI", "NO",
    "DK", "IN", "BR", "ZA", "AE", "NG",
]


def http_get_json(url: str, retries: int = 4, sleep: float = 0.25) -> dict:
    """GET a JSON:API URL with a descriptive User-Agent and simple backoff.

    Retries transient failures (timeouts, 429, 5xx). Raises on persistent
    client errors (e.g. 400) so the caller can skip that query.
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.api+json"},
    )
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = sleep * (2 ** attempt)
                print(f"[gleif] HTTP {e.code} on {url} -> retry in {wait:.1f}s")
                time.sleep(wait)
                last_err = e
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                wait = sleep * (2 ** attempt)
                print(f"[gleif] {e} -> retry in {wait:.1f}s")
                time.sleep(wait)
                last_err = e
                continue
            raise
    raise last_err if last_err else RuntimeError("unreachable")


def _iso_date(value) -> str:
    """Truncate an ISO datetime ('2012-11-29T...Z') to a clean ISO date."""
    if isinstance(value, str) and len(value) >= 10:
        return value[:10]
    return ""


def resolve_parent_lei(record: dict, cache: dict, sleep: float) -> str:
    """Return the direct-parent LEI, or '' if none is reported.

    The lei-records payload exposes a ``direct-parent`` relationship that, when a
    parent exists, links to a ``lei-record`` sub-resource whose ``data.id`` is the
    parent LEI (the link URL itself only contains the *child* LEI). We resolve it
    with one cached GET; any failure degrades to blank.
    """
    dp = (record.get("relationships") or {}).get("direct-parent") or {}
    links = dp.get("links") or {}
    purl = links.get("lei-record")
    if not purl:  # only a reporting-exception link, or no parent at all
        return ""
    if purl in cache:
        return cache[purl]
    plei = ""
    try:
        data = http_get_json(purl)
        plei = (data.get("data") or {}).get("id") or ""
    except Exception as e:  # noqa: BLE001 - resilience: never fail the whole run
        print(f"[gleif] parent resolve failed ({e}); leaving blank")
    cache[purl] = plei
    time.sleep(sleep)
    return plei


def flatten(record: dict, parent_cache: dict, sleep: float) -> dict | None:
    """Flatten one nested lei-record to a single clean row, or None if unusable."""
    attrs = record.get("attributes") or {}
    entity = attrs.get("entity") or {}
    reg = attrs.get("registration") or {}
    lei = record.get("id") or attrs.get("lei") or ""
    name = (entity.get("legalName") or {}).get("name") or ""
    if len(lei) != 20 or not name:
        return None
    legal_form = entity.get("legalForm") or {}
    status = entity.get("status") or ""
    if status == "NULL":  # GLEIF's "unspecified" sentinel -> read as blank
        status = ""
    return {
        "lei": lei,
        "legal_name": name,
        "jurisdiction": entity.get("jurisdiction") or "",
        "legal_form": legal_form.get("id") or legal_form.get("other") or "",
        "entity_status": status,
        "registration_status": reg.get("status") or "",
        "headquarters_country": (entity.get("headquartersAddress") or {}).get("country") or "",
        "legal_address_country": (entity.get("legalAddress") or {}).get("country") or "",
        "parent_lei": resolve_parent_lei(record, parent_cache, sleep),
        "registration_date": _iso_date(reg.get("initialRegistrationDate")),
        "next_renewal_date": _iso_date(reg.get("nextRenewalDate")),
    }


def build_url(page_size: int, page_number: int, sort: str, jurisdiction: str | None) -> str:
    params = {"page[size]": page_size, "page[number]": page_number}
    if sort:
        params["sort"] = sort
    if jurisdiction:
        params["filter[entity.jurisdiction]"] = jurisdiction
    return API + "?" + urllib.parse.urlencode(params)


def collect(args) -> list[dict]:
    rows: list[dict] = []
    seen_lei: set[str] = set()
    seen_name: set[str] = set()
    parent_cache: dict[str, str] = {}

    # query plan: one (jurisdiction, page) per fetch. Empty jurisdiction list ->
    # plain paginate-from-page-1 fallback.
    jurisdictions = args.jurisdictions if args.jurisdictions else [None]

    def want_more() -> bool:
        return len(rows) < args.max_rows

    for jur in jurisdictions:
        if not want_more():
            break
        for page in range(1, args.pages + 1):
            if not want_more():
                break
            url = build_url(args.page_size, page, args.sort, jur)
            try:
                payload = http_get_json(url)
            except urllib.error.HTTPError as e:
                print(f"[gleif] skip {jur or 'page'} p{page}: HTTP {e.code}")
                break  # no point paging deeper on a client error
            data = payload.get("data") or []
            if not data:
                break
            kept = 0
            for rec in data:
                if not want_more():
                    break
                row = flatten(rec, parent_cache, args.sleep)
                if row is None:
                    continue
                if row["lei"] in seen_lei or row["legal_name"] in seen_name:
                    continue  # distinct lei AND distinct legal_name
                rows.append(row)
                seen_lei.add(row["lei"])
                seen_name.add(row["legal_name"])
                kept += 1
            tag = jur or "(unfiltered)"
            print(f"[gleif] {tag:<8} p{page}: +{kept} rows (total {len(rows)})")
            time.sleep(args.sleep)
    return rows


def write_outputs(rows: list[dict], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows, columns=COLUMNS)
    csv_path = os.path.join(out_dir, "entity_register.csv")
    xlsx_path = os.path.join(out_dir, "entity_register.xlsx")
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False, sheet_name=SHEET_NAME)
    size = os.path.getsize(csv_path) / 1e3
    print(f"[gleif] wrote {csv_path} / {xlsx_path}  "
          f"({len(df)} rows, {df.shape[1]} cols, csv {size:.0f} KB, "
          f"sheet {SHEET_NAME!r})")
    with_parent = int((df["parent_lei"].astype(str).str.len() == 20).sum())
    print(f"[gleif] distinct lei={df['lei'].nunique()}, "
          f"distinct legal_name={df['legal_name'].nunique()}, "
          f"rows with parent_lei={with_parent}, "
          f"jurisdictions={df['jurisdiction'].nunique()}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/gleif", help="output directory")
    ap.add_argument("--pages", type=int, default=1,
                    help="API pages to pull PER jurisdiction (default 1)")
    ap.add_argument("--page-size", type=int, default=20,
                    help="records per page per jurisdiction (default 20)")
    ap.add_argument("--max-rows", type=int, default=500,
                    help="hard cap on final rows (default 500)")
    ap.add_argument("--sort", default="lei",
                    help="JSON:API sort field; 'lei' spreads dates/status. "
                         "Pass '' to use the API default order.")
    ap.add_argument("--jurisdictions", default=",".join(DEFAULT_JURISDICTIONS),
                    help="comma-separated ISO jurisdictions to balance across. "
                         "Pass '' to paginate from page 1 unfiltered.")
    ap.add_argument("--sleep", type=float, default=0.25,
                    help="politeness delay between requests (seconds)")
    args = ap.parse_args()
    args.jurisdictions = [j.strip() for j in args.jurisdictions.split(",") if j.strip()]

    rows = collect(args)
    if not rows:
        raise SystemExit("[gleif] no rows collected — check connectivity/API.")
    write_outputs(rows, args.out)


if __name__ == "__main__":
    main()
