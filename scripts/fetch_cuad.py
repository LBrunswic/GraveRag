#!/usr/bin/env python
"""Fetch a SMALL, license-clean tabular sample from CUAD (Contract Understanding
Atticus Dataset) and convert it to .csv / .xlsx.

SOURCE  : CUAD v1 (The Atticus Project)
REPO    : https://github.com/TheAtticusProject/cuad
DATA ZIP: https://raw.githubusercontent.com/TheAtticusProject/cuad/main/data.zip
HF MIRR.: https://huggingface.co/datasets/theatticusproject/cuad-qa  (fallback)
LICENSE : CC BY 4.0  (https://creativecommons.org/licenses/by/4.0/) -- attribution
          required; commercial use OK; small-sample redistribution OK.

CUAD ships ``CUADv1.json`` in SQuAD/extractive-QA format: 510 commercial
contracts, each with the full contract text and 41 clause-category questions
("Highlight the parts ... related to '<Category>' ...") plus expert-annotated
extractive answer spans. Categories include Governing Law, Effective Date,
Expiration Date, Cap On Liability, License Grant, Anti-Assignment, ...

This script flattens that into a tidy legal-clause table -- one row per
(contract, clause_category) whose answer span is a real, non-empty clause --
sampling across DIVERSE contracts and ALL 41 categories, and back-filling each
row's ``governing_law`` from the SAME contract's Governing Law clause.

Output columns: contract_id, contract_title, clause_category, clause_text,
governing_law.

Usage:
    python scripts/fetch_cuad.py --out data/cuad
    # reuse an already-downloaded data.zip (skips the ~18 MB download):
    python scripts/fetch_cuad.py --zip-cache /tmp/atticus_cache/cuad_data.zip
"""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
import zipfile
from collections import defaultdict

import pandas as pd

USER_AGENT = "TabCL demo leo@brunswic.fr"
DATA_URL = "https://raw.githubusercontent.com/TheAtticusProject/cuad/main/data.zip"
JSON_MEMBER = "CUADv1.json"
GOV_CATEGORY = "Governing Law"
CAT_RE = re.compile(r'related to "([^"]+)"')
MIN_SPAN_CHARS = 15


def download_zip(dest: str) -> None:
    print(f"[fetch] GET {DATA_URL}  (User-Agent: {USER_AGENT!r})")
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": USER_AGENT,
                                                    "Accept-Encoding": "gzip, deflate"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())
    print(f"[fetch] saved {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")


def best_span(answers: list) -> str:
    """Longest answer span (whitespace-collapsed) among a qa's answers."""
    txts = [re.sub(r"\s+", " ", a.get("text", "")).strip() for a in answers]
    txts = [t for t in txts if t]
    return max(txts, key=len) if txts else ""


def truncate(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n].rstrip() + " ..."


def pick_spread(items: list, k: int) -> list:
    """Evenly-spaced sample of ``k`` items across a list (preserves diversity
    of the underlying contract range)."""
    n = len(items)
    if n <= k:
        return items
    idxs = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    out = [items[i] for i in idxs]
    if len(out) < k:  # restore count lost to rounding collisions
        chosen = set(idxs)
        for i in range(n):
            if i not in chosen:
                out.append(items[i])
                if len(out) >= k:
                    break
    return out


def build_sample(zip_path: str, out_dir: str, per_cat: int,
                 max_clause: int, max_gov: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(JSON_MEMBER) as fh:
            doc = json.load(fh)
    contracts = doc["data"]
    print(f"[fetch] loaded {JSON_MEMBER}: {len(contracts)} contracts")

    cat_rows: dict[str, list] = defaultdict(list)  # category -> [(cid, title, span)]
    gov_map: dict[str, str] = {}                   # cid -> governing-law span
    for idx, c in enumerate(contracts):
        cid = f"cuad_{idx:03d}"
        title = c.get("title", "")
        best: dict[str, str] = {}
        for p in c["paragraphs"]:
            for q in p["qas"]:
                m = CAT_RE.search(q["question"])
                if not m:
                    continue
                cat = m.group(1)
                span = best_span(q.get("answers") or [])
                if len(span) >= MIN_SPAN_CHARS and len(span) > len(best.get(cat, "")):
                    best[cat] = span
        if GOV_CATEGORY in best:
            gov_map[cid] = best[GOV_CATEGORY]
        for cat, span in best.items():
            cat_rows[cat].append((cid, title, span))

    rows = []
    for cat in sorted(cat_rows):
        items = sorted(cat_rows[cat], key=lambda r: r[0])  # by contract id
        for cid, title, span in pick_spread(items, per_cat):
            rows.append({
                "contract_id": cid,
                "contract_title": title,
                "clause_category": cat,
                "clause_text": truncate(span, max_clause),
                "governing_law": truncate(gov_map.get(cid, ""), max_gov),
            })

    df = pd.DataFrame(rows, columns=["contract_id", "contract_title",
                                     "clause_category", "clause_text",
                                     "governing_law"])
    df = df.drop_duplicates(subset=["contract_id", "clause_category"]).reset_index(drop=True)

    csv_path = os.path.join(out_dir, "legal_clause_table.csv")
    xlsx_path = os.path.join(out_dir, "legal_clause_table.xlsx")
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False, sheet_name="cuad_clauses")
    print(f"[fetch] wrote {csv_path} / .xlsx  ({len(df)} rows, {df.shape[1]} cols)")
    print(f"[fetch] categories={df['clause_category'].nunique()} "
          f"distinct_contracts={df['contract_id'].nunique()} "
          f"governing_law_filled={(df['governing_law'].str.len() > 0).sum()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/cuad")
    ap.add_argument("--zip-cache", default=None,
                    help="path to an already-downloaded cuad data.zip (skip download)")
    ap.add_argument("--per-cat", type=int, default=10,
                    help="rows to keep per clause category (~per_cat*41 total)")
    ap.add_argument("--max-clause", type=int, default=1000)
    ap.add_argument("--max-gov", type=int, default=400)
    args = ap.parse_args()

    zip_path = args.zip_cache
    if zip_path and os.path.exists(zip_path):
        print(f"[fetch] reusing cached zip {zip_path}")
    else:
        zip_path = zip_path or "/tmp/atticus_cache/cuad_data.zip"
        os.makedirs(os.path.dirname(zip_path), exist_ok=True)
        download_zip(zip_path)

    build_sample(zip_path, args.out, args.per_cat, args.max_clause, args.max_gov)


if __name__ == "__main__":
    main()
