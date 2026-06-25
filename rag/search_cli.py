#!/usr/bin/env python
"""Run a free-text query against the TabCL index and pretty-print ranked rows.

Usage:
    python -m rag.search_cli "USD interest-rate swaps maturing in 2027 with notional over 50M"
    python -m rag.search_cli -k 5 --tabicl "EUR fixed bonds over 10M under English law"
    python -m rag.search_cli --no-rerank --no-llm "cancelled CDS with Meridian"
"""
from __future__ import annotations

import argparse
import time

from rag.retrieval.pipeline import RetrievalEngine, DEFAULT_DB

_KEY_FIELDS = ["currency", "instrument", "notional", "maturity_date",
               "counterparty_name", "governing_law", "status", "value_num", "tag"]


def _fmt_fields(fields: dict) -> str:
    bits = []
    for kf in _KEY_FIELDS:
        if kf in fields:
            v = fields[kf]
            if kf in ("notional", "value_num") and isinstance(v, (int, float)):
                v = f"{v:,.0f}"
            bits.append(f"{kf}={v}")
    return "  ".join(bits)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--tabicl", action="store_true", help="enable TabICL channel")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false")
    ap.add_argument("--no-llm", dest="llm", action="store_false")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    eng = RetrievalEngine(db_path=args.db, device=args.device)
    t0 = time.time()
    res = eng.search(args.query, k=args.k, use_tabicl=args.tabicl,
                     use_reranker=args.rerank, use_llm=args.llm, verbose=True)
    dt = time.time() - t0

    print(f"\nQuery: {args.query!r}")
    print(f"tabicl={args.tabicl} rerank={args.rerank} llm={args.llm} "
          f"-> {len(res)} hits in {dt:.2f}s\n")
    for r in res:
        sc = r["scores"]
        print(f"#{r['rank']:>2}  [{r['table_family']}]  {r['file']} :: {r['sheet']} :: row {r['row_index']}")
        print(f"     {_fmt_fields(r['fields'])}")
        print(f"     scores: hybrid_rrf={sc['hybrid_rrf']} fused_rrf={sc['fused_rrf']} "
              f"tabicl_sim={sc['tabicl_sim']} cross={sc['cross']}")
        snippet = r["text"][:160].replace("\n", " ")
        print(f"     text: {snippet}")
        print()


if __name__ == "__main__":
    main()
