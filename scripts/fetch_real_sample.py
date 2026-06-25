#!/usr/bin/env python
"""Fetch a SMALL, license-clean real sample from the SEC EDGAR Financial
Statement Data Sets and convert it to .csv / .xlsx.

SOURCE  : SEC EDGAR Financial Statement Data Sets
LANDING : https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets
ZIP     : https://www.sec.gov/files/dera/data/financial-statement-data-sets/<YYYY>q<Q>.zip
LICENSE : U.S. Government work -> public domain (17 U.S.C. 105). The datahub.io
          repackaging labels it ODC-PDDL-1.0. Redistribution-safe.

SEC ACCESS POLICY: automated requests MUST send a descriptive ``User-Agent``
identifying the requester (name + contact email), and traffic is rate-limited.
The doc/landing *HTML* pages sometimes 403 automated fetchers, but the data
ZIPs under ``files.sec.gov`` are reachable with a proper User-Agent.

Each quarterly zip contains 4 tab-delimited tables:
    sub.txt  submissions (PK ``adsh`` = 20-char accession number)
    num.txt  numeric XBRL facts (adsh, tag, version, ddate, qtrs, uom,
             segments, coreg, value, footnote)
    tag.txt  tag / label dictionary
    pre.txt  statement presentation / line-item ordering

This script keeps the output tiny: a few hundred submissions (10-K / 10-Q only)
plus a few thousand of their numeric facts.

Usage:
    python scripts/fetch_real_sample.py --quarter 2024q4 --out data/real_sample
    # reuse an already-downloaded zip (skips the ~123 MB download):
    python scripts/fetch_real_sample.py --zip-cache /tmp/sec_2024q4.zip
"""
from __future__ import annotations

import argparse
import io
import os
import urllib.request
import zipfile

import pandas as pd

USER_AGENT = "TabCL demo leo@brunswic.fr"
BASE_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets"

SUB_COLS = ["adsh", "cik", "name", "sic", "countryba", "stprba", "cityba",
            "form", "period", "fy", "fp", "filed", "accepted"]


def download_zip(quarter: str, dest: str) -> None:
    url = f"{BASE_URL}/{quarter}.zip"
    print(f"[fetch] GET {url}  (User-Agent: {USER_AGENT!r})")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept-Encoding": "gzip, deflate"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())
    print(f"[fetch] saved {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")


def read_member_lines(zf: zipfile.ZipFile, member: str, max_lines: int) -> str:
    """Stream the first ``max_lines`` lines of a zip member without inflating
    the whole (potentially 500 MB+) file."""
    buf = io.StringIO()
    with zf.open(member) as fh:
        text = io.TextIOWrapper(fh, encoding="latin-1")
        for i, line in enumerate(text):
            if i >= max_lines:
                break
            buf.write(line)
    return buf.getvalue()


def build_sample(zip_path: str, out_dir: str, n_subs: int, num_head: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        # --- submissions (small file, read fully) ---
        with zf.open("sub.txt") as fh:
            sub = pd.read_csv(fh, sep="\t", dtype=str, encoding="latin-1",
                              low_memory=False)
        sub_small = sub[sub["form"].isin(["10-K", "10-Q"])].copy()
        sub_small = sub_small.sort_values(["cik", "adsh"]).head(n_subs)
        keep = [c for c in SUB_COLS if c in sub_small.columns]
        sub_small = sub_small[keep].reset_index(drop=True)
        adsh_set = set(sub_small["adsh"])

        # --- numeric facts (huge file: read only a head slice, then filter) ---
        num_text = read_member_lines(zf, "num.txt", num_head)
        num = pd.read_csv(io.StringIO(num_text), sep="\t", dtype=str,
                          encoding="latin-1", low_memory=False)
        num_small = num[num["adsh"].isin(adsh_set)].copy()
        # keep a manageable, readable slice
        num_small = num_small.head(6000).reset_index(drop=True)
        if "value" in num_small.columns:
            num_small["value"] = pd.to_numeric(num_small["value"], errors="coerce")

    # write csv + xlsx
    for name, df in [("edgar_submissions", sub_small),
                     ("edgar_numeric_facts", num_small)]:
        df.to_csv(os.path.join(out_dir, name + ".csv"), index=False)
        df.to_excel(os.path.join(out_dir, name + ".xlsx"), index=False)
        print(f"[fetch] wrote {name}.csv / .xlsx  ({len(df)} rows, {df.shape[1]} cols)")

    print(f"[fetch] submissions={len(sub_small)} (10-K/10-Q), "
          f"numeric_facts={len(num_small)} for {len(adsh_set)} filings.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quarter", default="2024q4", help="e.g. 2024q4")
    ap.add_argument("--out", default="data/real_sample")
    ap.add_argument("--zip-cache", default=None,
                    help="path to an already-downloaded quarter zip (skip download)")
    ap.add_argument("--n-subs", type=int, default=150)
    ap.add_argument("--num-head", type=int, default=120000,
                    help="how many lines of num.txt to scan (keeps it fast/small)")
    args = ap.parse_args()

    zip_path = args.zip_cache
    if zip_path and os.path.exists(zip_path):
        print(f"[fetch] reusing cached zip {zip_path}")
    else:
        zip_path = zip_path or f"/tmp/sec_{args.quarter}.zip"
        download_zip(args.quarter, zip_path)

    build_sample(zip_path, args.out, args.n_subs, args.num_head)


if __name__ == "__main__":
    main()
