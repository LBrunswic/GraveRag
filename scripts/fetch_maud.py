#!/usr/bin/env python
"""Fetch a SMALL, license-clean tabular sample from MAUD (Merger Agreement
Understanding Dataset) and convert it to .csv / .xlsx.

SOURCE  : MAUD (The Atticus Project; ABA 2021 Public Target Deal Points Study)
REPO    : https://github.com/TheAtticusProject/maud
DATA ZIP: https://raw.githubusercontent.com/TheAtticusProject/maud/main/data.zip
PAPER   : https://arxiv.org/abs/2301.00876
LICENSE : CC BY 4.0  (https://creativecommons.org/licenses/by/4.0/) -- attribution
          required; commercial use OK; small-sample redistribution OK.

MAUD ships processed long-format CSVs (``MAUD_test.csv`` / ``MAUD_dev.csv`` /
``MAUD_train.csv``) with columns: data_type, contract_name, text, answer, label,
question, subquestion, text_type, id, category. It covers 152 merger agreements
and 92 deal-point questions (further split by subquestion into ~144 distinct
deal points), each with the expert categorical ``answer`` and the supporting
clause ``text`` span.

This script flattens the ``data_type == 'main'`` (real expert annotations, not
the synthetic counterfactual/abridged rows) into a tidy deal-point table -- one
row per (agreement, deal_point) with the expert answer and a (truncated)
supporting clause span -- sampling across DIVERSE agreements and ALL deal points.

Output columns: agreement_id, deal_point, answer, clause_text, governing_law.
(``governing_law`` is intentionally blank: MAUD's deal points cover merger
mechanics, not the agreement's governing-law clause.)

Usage:
    python scripts/fetch_maud.py --out data/maud
    # reuse an already-downloaded data.zip (skips the ~33 MB download):
    python scripts/fetch_maud.py --zip-cache /tmp/atticus_cache/maud_data.zip
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import urllib.request
import zipfile
from collections import defaultdict

import pandas as pd

USER_AGENT = "TabCL demo leo@brunswic.fr"
DATA_URL = "https://raw.githubusercontent.com/TheAtticusProject/maud/main/data.zip"
# test+dev already cover all 152 agreements + all 144 deal points (>=5 each),
# so we skip the 81 MB train member for a fast, small fetch.
MEMBERS = ["data/MAUD_test.csv", "data/MAUD_dev.csv"]
MIN_SPAN_CHARS = 15
PLACEHOLDERS = {"", "none", "(none entered)", "<none>", "nan"}

csv.field_size_limit(10 ** 9)  # MAUD clause spans can be very long


def download_zip(dest: str) -> None:
    print(f"[fetch] GET {DATA_URL}  (User-Agent: {USER_AGENT!r})")
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": USER_AGENT,
                                                    "Accept-Encoding": "gzip, deflate"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())
    print(f"[fetch] saved {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")


def clean_deal_point(question: str, subquestion: str) -> str:
    """Short deal-point label: the question minus its trailing '-Answer', with
    the subquestion appended when present (this composite key is unique per
    agreement)."""
    q = re.sub(r"[-\s]*Answer$", "", (question or "")).strip()
    sq = (subquestion or "").strip()
    return f"{q}: {sq}" if sq and sq != "<NONE>" else q


def truncate(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", (s or "")).strip()
    return s if len(s) <= n else s[:n].rstrip() + " ..."


def contract_num(name: str) -> int:
    m = re.search(r"(\d+)", name or "")
    return int(m.group(1)) if m else 0


def build_sample(zip_path: str, out_dir: str, n_rows: int, max_per_dp: int,
                 max_clause: int, max_answer: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rows_by_dp: dict[str, list] = defaultdict(list)  # deal_point -> [(aid, ans, span)]
    with zipfile.ZipFile(zip_path) as zf:
        for member in MEMBERS:
            with zf.open(member) as fh:
                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8"))
                for r in reader:
                    if r.get("data_type") != "main":
                        continue
                    ans = (r.get("answer") or "").strip()
                    if ans.lower() in PLACEHOLDERS:
                        continue
                    span = re.sub(r"\s+", " ", r.get("text", "")).strip()
                    if len(span) < MIN_SPAN_CHARS:
                        continue
                    dp = clean_deal_point(r.get("question", ""), r.get("subquestion", ""))
                    rows_by_dp[dp].append((r["contract_name"], ans, span))
    print(f"[fetch] read {sum(len(v) for v in rows_by_dp.values())} valid "
          f"'main' annotations across {len(rows_by_dp)} deal points")

    # candidate agreements per deal point, sorted numerically
    by_dp = {dp: sorted(items, key=lambda x: contract_num(x[0]))
             for dp, items in rows_by_dp.items()}
    sorted_dps = sorted(by_dp)

    # breadth-first round-robin: every deal point is represented (round 0) before
    # any gets a 2nd/3rd row. Within each (deal_point, round) the agreement is
    # picked by a global counter * 97 (coprime to typical fleet sizes) so the
    # chosen agreements scatter across the whole 152-agreement fleet instead of
    # collapsing onto the lowest-numbered ones -> maximises distinct agreements.
    rows, seen = [], set()
    g = 0
    for r in range(max_per_dp):
        for dp in sorted_dps:
            if len(rows) >= n_rows:
                break
            cands = by_dp[dp]
            n = len(cands)
            if r >= n:
                continue
            start = (g * 97) % n
            g += 1
            for d in range(n):
                aid, ans, span = cands[(start + d) % n]
                if (aid, dp) in seen:
                    continue
                seen.add((aid, dp))
                rows.append({
                    "agreement_id": aid,
                    "deal_point": dp,
                    "answer": truncate(ans, max_answer),
                    "clause_text": truncate(span, max_clause),
                    "governing_law": "",
                })
                break
        if len(rows) >= n_rows:
            break

    df = pd.DataFrame(rows, columns=["agreement_id", "deal_point", "answer",
                                     "clause_text", "governing_law"])
    df = df.drop_duplicates(subset=["agreement_id", "deal_point"]).reset_index(drop=True)

    csv_path = os.path.join(out_dir, "deal_point_table.csv")
    xlsx_path = os.path.join(out_dir, "deal_point_table.xlsx")
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False, sheet_name="maud_deal_points")
    print(f"[fetch] wrote {csv_path} / .xlsx  ({len(df)} rows, {df.shape[1]} cols)")
    print(f"[fetch] deal_points={df['deal_point'].nunique()} "
          f"agreements={df['agreement_id'].nunique()} "
          f"answer_filled={(df['answer'].str.len() > 0).sum()} "
          f"clause_filled={(df['clause_text'].str.len() > 0).sum()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/maud")
    ap.add_argument("--zip-cache", default=None,
                    help="path to an already-downloaded maud data.zip (skip download)")
    ap.add_argument("--n-rows", type=int, default=400, help="target row count")
    ap.add_argument("--max-per-dp", type=int, default=4,
                    help="cap rows per deal point (breadth-first round-robin)")
    ap.add_argument("--max-clause", type=int, default=700)
    ap.add_argument("--max-answer", type=int, default=400)
    args = ap.parse_args()

    zip_path = args.zip_cache
    if zip_path and os.path.exists(zip_path):
        print(f"[fetch] reusing cached zip {zip_path}")
    else:
        zip_path = zip_path or "/tmp/atticus_cache/maud_data.zip"
        os.makedirs(os.path.dirname(zip_path), exist_ok=True)
        download_zip(zip_path)

    build_sample(zip_path, args.out, args.n_rows, args.max_per_dp,
                 args.max_clause, args.max_answer)


if __name__ == "__main__":
    main()
