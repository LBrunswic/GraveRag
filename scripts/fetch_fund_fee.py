#!/usr/bin/env python
"""Fetch a SMALL, license-clean real sample of mutual-fund FEE rows from the SEC
Mutual Fund Prospectus Risk/Return Summary Data Sets and convert it to .csv / .xlsx.

SOURCE  : SEC Mutual Fund Prospectus Risk/Return Summary Data Sets
LANDING : https://www.sec.gov/data-research/sec-markets-data/mutual-fund-prospectus-riskreturn-summary-data-sets
ZIP     : https://www.sec.gov/files/dera/data/mutual-fund-prospectus-risk/return-summary-data-sets/<YYYY>q<Q>_rr1.zip
          (NOTE the embedded slash ".../mutual-fund-prospectus-risk/return-summary-data-sets/..."
          and the "_rr1.zip" suffix -- verified live 2026-06-25 against the landing page.)
LICENSE : U.S. Government work -> public domain (17 U.S.C. 105). SEC EDGAR data is
          not subject to copyright; redistribution-safe.

SEC ACCESS POLICY: automated requests MUST send a descriptive ``User-Agent``
identifying the requester (name + contact email), and traffic is rate-limited.
The data ZIPs under ``www.sec.gov/files`` are reachable with a proper User-Agent.

Each quarterly Risk/Return zip contains tab-delimited tables (same family as the
EDGAR Financial Statement Data Sets, but ``.tsv`` not ``.txt``):
    sub.tsv  submissions / registrants (PK ``adsh`` = 20-char accession number)
    num.tsv  numeric XBRL facts (adsh, tag, version, ddate, uom, series, class,
             ..., value, ...)   <- the fee numbers live here
    txt.tsv  text facts (huge, ~186 MB -- NOT read by this script)
    tag.tsv  tag / label dictionary
    lab.tsv  labels
    cal.tsv  calculation linkbase

This script pivots the per-fact ``num.tsv`` rows into ONE ROW PER FUND SHARE-CLASS
keyed by (adsh, series, class), pulling the Risk/Return taxonomy fee tags into
clean columns, then joins ``sub.tsv`` for the registrant/fund name. Output stays
tiny: a few hundred fund-class rows.

Usage:
    python scripts/fetch_fund_fee.py --quarter 2024q4 --out data/fund_fee
    # reuse an already-downloaded zip (skips the ~39 MB download):
    python scripts/fetch_fund_fee.py --zip-cache /tmp/sec_rr_2024q4.zip --out data/fund_fee
"""
from __future__ import annotations

import argparse
import io
import os
import urllib.request
import zipfile

import pandas as pd

USER_AGENT = "TabCL demo leo@brunswic.fr"
BASE_URL = ("https://www.sec.gov/files/dera/data/"
            "mutual-fund-prospectus-risk/return-summary-data-sets")
SHEET_NAME = "fund_fee"

# XBRL Risk/Return taxonomy fee tag  ->  clean output column.
# All "*OverAssets" / "*OverOfferingPrice" tags carry uom="pure" (decimal ratio,
# e.g. 0.0075 = 0.75%).  ExpenseExampleYear01 is the ONE exception: uom="USD",
# a dollar amount for a hypothetical $10,000 investment (e.g. 77.0 = $77).
TAG_MAP = {
    "ExpensesOverAssets": "expense_ratio",                              # gross expense ratio
    "ManagementFeesOverAssets": "management_fee",
    "DistributionAndService12b1FeesOverAssets": "distribution_12b1_fee",
    "OtherExpensesOverAssets": "other_expenses",
    "NetExpensesOverAssets": "net_expense_ratio",
    "FeeWaiverOrReimbursementOverAssets": "fee_waiver",                 # often negative (a reduction)
    "ExpenseExampleYear01": "expense_example_1yr",                      # USD dollars, not a ratio
    "MaximumSalesChargeImposedOnPurchasesOverOfferingPrice": "max_sales_charge",
}

# Final column order (as registered for the ontology family).
OUT_COLS = ["fund_id", "fund_name", "share_class",
            "expense_ratio", "management_fee", "distribution_12b1_fee",
            "other_expenses", "net_expense_ratio", "fee_waiver",
            "expense_example_1yr", "max_sales_charge"]

# Rows are kept only if at least one of these "core" fee fields is populated.
CORE_FEES = ["expense_ratio", "management_fee", "net_expense_ratio"]


def download_zip(quarter: str, dest: str) -> None:
    url = f"{BASE_URL}/{quarter}_rr1.zip"
    print(f"[fetch] GET {url}  (User-Agent: {USER_AGENT!r})")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept-Encoding": "gzip, deflate"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())
    print(f"[fetch] saved {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")


def read_member_lines(zf: zipfile.ZipFile, member: str, max_lines: int) -> str:
    """Stream the first ``max_lines`` lines of a zip member without inflating the
    whole file (num.tsv is tens of MB; txt.tsv -- which we skip -- is ~186 MB)."""
    buf = io.StringIO()
    with zf.open(member) as fh:
        text = io.TextIOWrapper(fh, encoding="latin-1")
        for i, line in enumerate(text):
            if i >= max_lines:
                break
            buf.write(line)
    return buf.getvalue()


def build_sample(zip_path: str, out_dir: str, num_head: int,
                 max_rows: int, per_fund_cap: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        # --- submissions (small file, read fully) -> adsh -> registrant name ---
        with zf.open("sub.tsv") as fh:
            sub = pd.read_csv(fh, sep="\t", dtype=str, encoding="latin-1",
                              low_memory=False)
        name_map = dict(zip(sub["adsh"], sub["name"]))

        # --- numeric facts (read a head slice, then keep only fee tags) ---
        num_text = read_member_lines(zf, "num.tsv", num_head)
        num = pd.read_csv(io.StringIO(num_text), sep="\t", dtype=str,
                          encoding="latin-1", low_memory=False)

    fee = num[num["tag"].isin(TAG_MAP)].copy()
    fee["series"] = fee["series"].fillna("")
    fee["class"] = fee["class"].fillna("")
    fee["value"] = pd.to_numeric(fee["value"], errors="coerce")
    # one fact per (adsh, series, class, tag): prefer the most recent ddate
    fee = fee.sort_values(["adsh", "series", "class", "tag", "ddate"])
    fee = fee.drop_duplicates(["adsh", "series", "class", "tag"], keep="last")
    fee["col"] = fee["tag"].map(TAG_MAP)

    # pivot tag -> column, one row per share-class (adsh, series, class)
    piv = fee.pivot_table(index=["adsh", "series", "class"], columns="col",
                          values="value", aggfunc="first").reset_index()
    piv.columns.name = None

    # drop rows where every core fee field is null
    piv = piv.dropna(subset=[c for c in CORE_FEES if c in piv.columns], how="all")

    # build clean identity columns
    def _fund_id(r):
        parts = [r["adsh"], r["series"], r["class"]]
        return "_".join(p for p in parts if p)
    piv["fund_id"] = piv.apply(_fund_id, axis=1)
    piv["fund_name"] = piv["adsh"].map(name_map)
    piv["share_class"] = piv["class"]

    # deterministic selection that maximises DISTINCT funds: cap rows per
    # registrant so no single trust dominates, then take the head slice.
    piv = piv.sort_values(["adsh", "series", "class"]).reset_index(drop=True)
    piv = piv.groupby("fund_name", sort=False).head(per_fund_cap)
    piv = piv.head(max_rows).reset_index(drop=True)

    # ensure all output columns exist, in order
    for c in OUT_COLS:
        if c not in piv.columns:
            piv[c] = pd.NA
    out = piv[OUT_COLS].copy()
    # round ratio columns to a sane precision (XBRL stores e.g. 0.0050)
    ratio_cols = [c for c in OUT_COLS if c not in
                  ("fund_id", "fund_name", "share_class", "expense_example_1yr")]
    for c in ratio_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").round(6)

    csv_path = os.path.join(out_dir, "fund_fee_table.csv")
    xlsx_path = os.path.join(out_dir, "fund_fee_table.xlsx")
    out.to_csv(csv_path, index=False)
    out.to_excel(xlsx_path, index=False, sheet_name=SHEET_NAME)
    print(f"[fetch] wrote {csv_path}")
    print(f"[fetch] wrote {xlsx_path}  (sheet '{SHEET_NAME}')")
    print(f"[fetch] fund-class rows={len(out)}  distinct funds={out['fund_name'].nunique()}  "
          f"cols={out.shape[1]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quarter", default="2024q4", help="e.g. 2024q4")
    ap.add_argument("--out", default="data/fund_fee")
    ap.add_argument("--zip-cache", default=None,
                    help="path to an already-downloaded quarter zip (skip download)")
    ap.add_argument("--num-head", type=int, default=500000,
                    help="how many lines of num.tsv to scan (the 2024q4 file is "
                         "~232k rows, so the default reads it whole)")
    ap.add_argument("--max-rows", type=int, default=400,
                    help="cap on total fund-class rows in the sample")
    ap.add_argument("--per-fund-cap", type=int, default=4,
                    help="max rows kept per registrant (maximises distinct funds)")
    args = ap.parse_args()

    zip_path = args.zip_cache
    if zip_path and os.path.exists(zip_path):
        print(f"[fetch] reusing cached zip {zip_path}")
    else:
        zip_path = zip_path or f"/tmp/sec_rr_{args.quarter}.zip"
        download_zip(args.quarter, zip_path)

    build_sample(zip_path, args.out, args.num_head, args.max_rows, args.per_fund_cap)


if __name__ == "__main__":
    main()
