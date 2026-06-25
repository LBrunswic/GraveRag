#!/usr/bin/env python
"""Verify the Sprint-5 parser rework:

  1. CORRECTNESS — the SONIA / term-sheet case (Sprint-4 bug): regex now owns
     ``float_index=SONIA``, the LLM is NOT consulted (so it cannot infer
     ``book=RATES`` and exclude the null-``book`` term sheets). We confirm the
     retrieved rows are the GBP/SONIA term sheets and precision is intact.
  2. LATENCY — regex-only (fixed default path) vs the LLM fallback path.
  3. SINGLE-PARSE — ``search_with_parse`` returns ``(rows, parsed)`` from ONE parse.

Run after the index is built. Uses the fixed parser in ``rag/query/parser.py``.
"""
from __future__ import annotations

import time
import warnings

warnings.filterwarnings("ignore")

from rag.query.parser import parse_query, _ollama_pass
from rag.retrieval.pipeline import search_with_parse
from eval.queries import build_ground_truth


def section(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main():
    section("1. CORRECTNESS — SONIA / term-sheet (Sprint-4 book=RATES bug)")
    q = "GBP swaps referencing SONIA"
    parsed = parse_query(q, use_llm=True)   # use_llm=True, but regex covers it
    print(f"query: {q!r}")
    print(f"  parsed filters: {[(f.field, f.op, f.value, f.priority) for f in parsed.filters]}")
    print(f"  used_llm (should be False — regex-first): {parsed.used_llm}")
    assert any(f.field == "float_index" and f.value == "SONIA" for f in parsed.filters)
    assert not any(f.field == "book" for f in parsed.filters), "book filter leaked!"

    rows, parsed2 = search_with_parse(q, k=10, use_tabicl=False, use_llm=True)
    gtmap = {x["id"]: x for x in build_ground_truth()}
    gold = gtmap["q03_gbp_sonia"]["gt_uids"]
    hits = sum(1 for r in rows if r["row_uid"] in gold)
    fams = {r["table_family"] for r in rows}
    print(f"  retrieved {len(rows)} rows; precision@10 = {hits}/{len(rows)} "
          f"({hits/max(len(rows),1):.2f}); families = {fams}")
    print(f"  term_sheet rows present (NOT excluded): "
          f"{'term_sheet' in fams}  -> {sum(1 for r in rows if r['table_family']=='term_sheet')}/{len(rows)}")

    section("2. LATENCY — regex-only vs LLM fallback path")
    qs = [x["text"] for x in build_ground_truth()]
    # regex-only (the path covered queries now take)
    t = time.time()
    n_llm = 0
    for s in qs:
        p = parse_query(s, use_llm=True)   # regex-first: LLM only if regex empty
        n_llm += int(p.used_llm)
    dt_default = time.time() - t
    print(f"  default (regex-first) parse of {len(qs)} queries: {dt_default:.4f}s "
          f"total ({dt_default/len(qs)*1000:.3f} ms/query); LLM invoked on {n_llm}/{len(qs)}")

    # force the LLM on every query (the OLD always-call-LLM behaviour) for comparison
    t = time.time()
    sample = qs[:5]
    for s in sample:
        _ollama_pass(s)
    dt_llm = time.time() - t
    print(f"  forced LLM call on {len(sample)} queries: {dt_llm:.2f}s total "
          f"({dt_llm/len(sample):.2f} s/query)")
    print(f"  => regex-first is ~{(dt_llm/len(sample)) / (dt_default/len(qs)):.0f}x "
          f"faster per query than the always-LLM path on covered queries.")

    section("3. SINGLE-PARSE — search_with_parse returns (rows, parsed) from ONE parse")
    rows, parsed = search_with_parse("USD credit default swaps", k=5, use_llm=False)
    print(f"  rows={len(rows)}  parsed.filters="
          f"{[(f.field, f.value) for f in parsed.filters]}  used_llm={parsed.used_llm}")
    print("  (server can replace its separate parse_query + search with this one call)")


if __name__ == "__main__":
    main()
