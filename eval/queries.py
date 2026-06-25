"""Labeled query set for TabCL retrieval evaluation.

We control the synthetic corpus, so ground truth is derived **programmatically**:
each query carries a structured ``predicate`` over the *canonicalized* row fields
(the exact same ``rag.ingest`` + ``rag.ontology`` normalization the index is built
from), and the set of matching ``row_uid`` is the gold relevant set. Nothing is
hand-labeled — the predicate IS the documented intent of the query.

Query set design (42 queries: the original 30 + a B3 additive set of 12
RANKING-DISCRIMINATING queries, q31-q42, exported as ``RANKING_QUERY_IDS``).
The first 30 are mostly answered by the structured prefilter (regex parse ==
GT predicate) so all channels TIE and ranking is invisible; q31-q42 keep ground
truth programmatic but are written so the regex parser extracts NO filter (or only
a broad non-isolating one), making dense/FTS ranking the deciding factor. A
deliberate mix of small-|GT| queries (recall@k is meaningful) and large-|GT|
queries (precision / MRR / nDCG are the signal) spans every required dimension:
  * instrument types          : IRS, CDS, OPTION, BASIS_SWAP, FRN, FIXED_BOND
  * currencies                : USD, EUR, GBP, JPY, CHF
  * date / year               : maturing 2027, maturing 2026
  * numeric thresholds        : notional > 50M / 10M / 100M / 1bn
  * float index               : SONIA, SOFR, SARON, EURIBOR, TONA
  * governing law             : English, New York, French, Japanese
  * status                    : CANCELLED, AMENDED, SETTLED
  * counterparty              : Concord Asset Mgmt, Granite Investment Bank
  * tenor                      : 10Y, 30Y (semantic — tenor is not regex-filtered)
  * semantic / free-text      : novation, compression/netting, DV01-within-limits,
                                unwound

Each predicate is ``fn(fields: dict, family: str) -> bool``.
"""
from __future__ import annotations

import os
from typing import Callable

# ------------------------------------------------------------------------- #
# small predicate helpers (operate on the canonical `fields` dict)
# ------------------------------------------------------------------------- #
def _num(f: dict, key: str):
    v = f.get(key)
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _free_text(f: dict) -> str:
    return " ".join(str(f.get(k, "")) for k in
                    ("comments", "desk_commentary", "clause_text")).lower()


# ------------------------------------------------------------------------- #
# the query set
# ------------------------------------------------------------------------- #
# Each entry: id, text, dimension(s), intended_filter (human doc), predicate.
QUERIES: list[dict] = [
    dict(
        id="q01_usd_irs_2027_over50m",
        text="USD interest-rate swaps maturing in 2027 with notional over 50M",
        dim="instrument+currency+year+threshold",
        intended_filter="currency=USD AND instrument=IRS AND maturity_year=2027 AND notional>50,000,000",
        predicate=lambda f, fam: f.get("currency") == "USD"
        and f.get("instrument") == "IRS" and f.get("maturity_year") == 2027
        and (_num(f, "notional") or 0) > 5e7,
    ),
    dict(
        id="q02_eur_fixed_bond_over10m",
        text="EUR fixed bonds over 10 million",
        dim="instrument+currency+threshold",
        intended_filter="currency=EUR AND instrument=FIXED_BOND AND notional>10,000,000",
        predicate=lambda f, fam: f.get("currency") == "EUR"
        and f.get("instrument") == "FIXED_BOND" and (_num(f, "notional") or 0) > 1e7,
    ),
    dict(
        id="q03_gbp_sonia",
        text="GBP swaps referencing SONIA",
        dim="float_index+currency  (Sprint-4 term-sheet/book=RATES case)",
        intended_filter="currency=GBP AND float_index=SONIA",
        predicate=lambda f, fam: f.get("currency") == "GBP"
        and f.get("float_index") == "SONIA",
    ),
    dict(
        id="q04_sofr_index",
        text="term sheets with SOFR as the floating index",
        dim="float_index",
        intended_filter="float_index=SOFR",
        predicate=lambda f, fam: f.get("float_index") == "SOFR",
    ),
    dict(
        id="q05_usd_cds",
        text="USD credit default swaps",
        dim="instrument+currency",
        intended_filter="currency=USD AND instrument=CDS",
        predicate=lambda f, fam: f.get("currency") == "USD"
        and f.get("instrument") == "CDS",
    ),
    dict(
        id="q06_english_law",
        text="term sheets governed by English law",
        dim="governing_law",
        intended_filter="governing_law CONTAINS 'English'",
        predicate=lambda f, fam: "english" in str(f.get("governing_law", "")).lower(),
    ),
    dict(
        id="q07_ny_law",
        text="trades governed by New York law",
        dim="governing_law",
        intended_filter="governing_law CONTAINS 'New York'",
        predicate=lambda f, fam: "new york" in str(f.get("governing_law", "")).lower(),
    ),
    dict(
        id="q08_cancelled",
        text="cancelled trades",
        dim="status",
        intended_filter="status=CANCELLED",
        predicate=lambda f, fam: f.get("status") == "CANCELLED",
    ),
    dict(
        id="q09_amended_usd",
        text="amended USD trades",
        dim="status+currency",
        intended_filter="status=AMENDED AND currency=USD",
        predicate=lambda f, fam: f.get("status") == "AMENDED"
        and f.get("currency") == "USD",
    ),
    dict(
        id="q10_jpy_over1bn",
        text="JPY trades with notional above 1 billion",
        dim="currency+threshold",
        intended_filter="currency=JPY AND notional>1,000,000,000",
        predicate=lambda f, fam: f.get("currency") == "JPY"
        and (_num(f, "notional") or 0) > 1e9,
    ),
    dict(
        id="q11_options_2026",
        text="options maturing in 2026",
        dim="instrument+year",
        intended_filter="instrument=OPTION AND maturity_year=2026",
        predicate=lambda f, fam: f.get("instrument") == "OPTION"
        and f.get("maturity_year") == 2026,
    ),
    dict(
        id="q12_10y_irs",
        text="10-year interest rate swaps",
        dim="instrument+tenor (tenor is NOT regex-filtered -> semantic)",
        intended_filter="instrument=IRS AND tenor='10Y'",
        predicate=lambda f, fam: f.get("instrument") == "IRS"
        and str(f.get("tenor")) == "10Y",
    ),
    dict(
        id="q13_eur_basis_swap",
        text="EUR basis swaps",
        dim="instrument+currency",
        intended_filter="currency=EUR AND instrument=BASIS_SWAP",
        predicate=lambda f, fam: f.get("currency") == "EUR"
        and f.get("instrument") == "BASIS_SWAP",
    ),
    dict(
        id="q14_frn",
        text="floating rate notes",
        dim="instrument",
        intended_filter="instrument=FRN",
        predicate=lambda f, fam: f.get("instrument") == "FRN",
    ),
    dict(
        id="q15_settled_gbp_over100m",
        text="settled GBP trades over 100 million",
        dim="status+currency+threshold",
        intended_filter="status=SETTLED AND currency=GBP AND notional>100,000,000",
        predicate=lambda f, fam: f.get("status") == "SETTLED"
        and f.get("currency") == "GBP" and (_num(f, "notional") or 0) > 1e8,
    ),
    dict(
        id="q16_french_law",
        text="instruments under French law",
        dim="governing_law",
        intended_filter="governing_law CONTAINS 'French'",
        predicate=lambda f, fam: "french" in str(f.get("governing_law", "")).lower(),
    ),
    dict(
        id="q17_chf_saron",
        text="CHF swaps using SARON",
        dim="float_index+currency",
        intended_filter="currency=CHF AND float_index=SARON",
        predicate=lambda f, fam: f.get("currency") == "CHF"
        and f.get("float_index") == "SARON",
    ),
    dict(
        id="q18_novation",
        text="trades that were novated to another counterparty",
        dim="semantic/free-text (no structured filter)",
        intended_filter="free_text CONTAINS 'novation'",
        predicate=lambda f, fam: "novation" in _free_text(f),
    ),
    dict(
        id="q19_compression_netting",
        text="compression and netting trades",
        dim="semantic/free-text (no structured filter)",
        intended_filter="free_text CONTAINS 'compression'",
        predicate=lambda f, fam: "compression" in _free_text(f),
    ),
    dict(
        id="q20_dv01_within_limits",
        text="positions where DV01 is within desk limits",
        dim="semantic/free-text (no structured filter)",
        intended_filter="free_text CONTAINS 'dv01 within'",
        predicate=lambda f, fam: "dv01 within" in _free_text(f),
    ),
    dict(
        id="q21_counterparty_concord",
        text="trades facing Concord Asset Mgmt",
        dim="counterparty (NOT regex-filtered -> semantic / LLM-soft)",
        intended_filter="counterparty_name CONTAINS 'Concord'",
        predicate=lambda f, fam: "concord" in str(f.get("counterparty_name", "")).lower(),
    ),
    # ------------------------------------------------------------------ #
    # Sprint-5 expansion (q22-q30): grow the set to 30, keep a spread of
    # small-|GT| (recall-meaningful) and large-|GT| (precision-focused) queries.
    # ------------------------------------------------------------------ #
    dict(
        id="q22_eur_irs",
        text="EUR interest rate swaps",
        dim="instrument+currency  (large |GT|, both core channels prefilterable)",
        intended_filter="currency=EUR AND instrument=IRS",
        predicate=lambda f, fam: f.get("currency") == "EUR"
        and f.get("instrument") == "IRS",
    ),
    dict(
        id="q23_japanese_law",
        text="trades governed by Japanese law",
        dim="governing_law",
        intended_filter="governing_law CONTAINS 'Japanese'",
        predicate=lambda f, fam: "japanese" in str(f.get("governing_law", "")).lower(),
    ),
    dict(
        id="q24_30y_tenor",
        text="30-year swaps",
        dim="tenor (NOT regex-filtered -> semantic); small |GT|",
        intended_filter="tenor='30Y'",
        predicate=lambda f, fam: str(f.get("tenor")) == "30Y",
    ),
    dict(
        id="q25_cds_2027",
        text="credit default swaps maturing in 2027",
        dim="instrument+year; small-mid |GT|",
        intended_filter="instrument=CDS AND maturity_year=2027",
        predicate=lambda f, fam: f.get("instrument") == "CDS"
        and f.get("maturity_year") == 2027,
    ),
    dict(
        id="q26_euribor",
        text="term sheets referencing EURIBOR",
        dim="float_index",
        intended_filter="float_index=EURIBOR",
        predicate=lambda f, fam: f.get("float_index") == "EURIBOR",
    ),
    dict(
        id="q27_tona",
        text="swaps referencing TONA",
        dim="float_index; small |GT|",
        intended_filter="float_index=TONA",
        predicate=lambda f, fam: f.get("float_index") == "TONA",
    ),
    dict(
        id="q28_usd_over100m",
        text="USD trades with notional over 100 million",
        dim="currency+threshold; large |GT|",
        intended_filter="currency=USD AND notional>100,000,000",
        predicate=lambda f, fam: f.get("currency") == "USD"
        and (_num(f, "notional") or 0) > 1e8,
    ),
    dict(
        id="q29_counterparty_granite",
        text="trades facing Granite Investment Bank",
        dim="counterparty (NOT regex-filtered -> semantic / LLM-soft)",
        intended_filter="counterparty_name CONTAINS 'Granite'",
        predicate=lambda f, fam: "granite" in str(f.get("counterparty_name", "")).lower(),
    ),
    dict(
        id="q30_unwind",
        text="trades that were unwound",
        dim="semantic/free-text (no structured filter)",
        intended_filter="free_text CONTAINS 'unwind'",
        predicate=lambda f, fam: "unwind" in _free_text(f),
    ),
    # ================================================================== #
    # B3 remediation (q31-q42): RANKING-DISCRIMINATING queries.
    #
    # The first 30 are mostly answered by the structured PREFILTER (the
    # regex parser turns the query into a `.where()` that equals the GT
    # predicate), so every channel returns the same filtered set and
    # dense/FTS/TabICL TIE — the eval cannot see ranking. These 12 keep
    # ground truth PROGRAMMATIC (same predicate-over-canonical-fields
    # contract) but are written so the regex parser extracts NO filter
    # (or only a broad, non-isolating one), forcing dense/FTS ranking to
    # carry the result. Verified evasion (eval, regex-only, use_llm=False):
    #   - paraphrase/free-text q31-q40 -> 0 regex filters (pure ranking)
    #   - filter-weak    q41/q42 -> only a broad currency filter that does
    #     NOT isolate the GT, so ranking still decides the top-10.
    # Membership is exported below as RANKING_QUERY_IDS for the subset
    # breakdown. Three sub-categories tagged in `dim`:
    #
    #  (A) PARAPHRASE  — same predicate-defined GT, surface text the regex
    #      parser will NOT convert to a structured filter (currency words
    #      not codes, instrument/law/status/index periphrases, spelled-out
    #      numbers) -> retrieval must rank semantically.
    #  (B) FREE-TEXT   — pure semantic queries over the ~32% free-text
    #      comment / desk_commentary fields; no structured filter possible.
    #  (C) FILTER-WEAK — the prefilter is broad (currency only) and does
    #      not isolate the GT, so ranking carries the precision.
    # ================================================================== #
    # ---- (A) PARAPHRASE: predicate-defined GT, regex extracts nothing ---
    dict(
        id="q31_dollar_rate_hedges",
        text="dollar-denominated interest-rate hedges",
        dim="PARAPHRASE: currency-word + instrument-periphrasis (no regex filter)",
        intended_filter="currency=USD AND instrument=IRS  (must be ranked, not filtered)",
        predicate=lambda f, fam: f.get("currency") == "USD"
        and f.get("instrument") == "IRS",
    ),
    dict(
        id="q32_law_of_england",
        text="contracts governed under the laws of England",
        dim="PARAPHRASE: governing-law periphrasis (no regex filter)",
        intended_filter="governing_law CONTAINS 'English'  (must be ranked)",
        predicate=lambda f, fam: "english" in str(f.get("governing_law", "")).lower(),
    ),
    dict(
        id="q33_called_off",
        text="trades that were called off",
        dim="PARAPHRASE: status periphrasis 'called off'->CANCELLED (no regex filter)",
        intended_filter="status=CANCELLED  (must be ranked; dense should bridge, FTS won't)",
        predicate=lambda f, fam: f.get("status") == "CANCELLED",
    ),
    dict(
        id="q34_credit_protection",
        text="credit protection contracts",
        dim="PARAPHRASE: instrument periphrasis 'credit protection'->CDS (no regex filter)",
        intended_filter="instrument=CDS  (must be ranked)",
        predicate=lambda f, fam: f.get("instrument") == "CDS",
    ),
    dict(
        id="q35_sterling_overnight",
        text="swaps tied to the sterling overnight index average",
        dim="PARAPHRASE: float-index periphrasis (the literal expansion of SONIA; no regex filter)",
        intended_filter="float_index=SONIA  (must be ranked; tests acronym bridging)",
        predicate=lambda f, fam: f.get("float_index") == "SONIA",
    ),
    dict(
        id="q36_jumbo_dollar_100m",
        text="jumbo dollar swaps above one hundred million",
        dim="PARAPHRASE: spelled-out threshold + currency-word (no regex filter; embeddings bad at >100M)",
        intended_filter="currency=USD AND notional>100,000,000  (must be ranked; expected hard)",
        predicate=lambda f, fam: f.get("currency") == "USD"
        and (_num(f, "notional") or 0) > 1e8,
    ),
    # ---- (B) FREE-TEXT: pure semantic over comment / desk_commentary ----
    dict(
        id="q37_back_to_back",
        text="trades booked as back-to-back hedges",
        dim="FREE-TEXT: comment field 'back-to-back' (no structured filter)",
        intended_filter="free_text CONTAINS 'back-to-back'",
        predicate=lambda f, fam: "back-to-back" in _free_text(f),
    ),
    dict(
        id="q38_positive_carry",
        text="positions with positive carry held into quarter-end",
        dim="FREE-TEXT: desk_commentary 'carry positive' (no structured filter)",
        intended_filter="free_text CONTAINS 'carry positive'",
        predicate=lambda f, fam: "carry positive" in _free_text(f),
    ),
    dict(
        id="q39_fat_finger",
        text="trades flagged as fat-finger input errors",
        dim="FREE-TEXT: comment field 'fat-finger' (no structured filter)",
        intended_filter="free_text CONTAINS 'fat-finger'",
        predicate=lambda f, fam: "fat-finger" in _free_text(f),
    ),
    dict(
        id="q40_credit_exposure",
        text="desk notes mentioning reduced credit exposure",
        dim="FREE-TEXT: desk_commentary 'credit exposure' (no structured filter)",
        intended_filter="free_text CONTAINS 'credit exposure'",
        predicate=lambda f, fam: "credit exposure" in _free_text(f),
    ),
    # ---- (C) FILTER-WEAK: broad currency prefilter, ranking carries -----
    dict(
        id="q41_usd_novated",
        text="USD trades that were later novated",
        dim="FILTER-WEAK: currency=USD prefilter is broad; GT=USD AND novation -> ranking carries",
        intended_filter="currency=USD AND free_text CONTAINS 'novation'",
        predicate=lambda f, fam: f.get("currency") == "USD"
        and "novation" in _free_text(f),
    ),
    dict(
        id="q42_eur_compression",
        text="EUR trades flagged for compression or netting",
        dim="FILTER-WEAK: currency=EUR prefilter is broad; GT=EUR AND compression -> ranking carries",
        intended_filter="currency=EUR AND free_text CONTAINS 'compression'",
        predicate=lambda f, fam: f.get("currency") == "EUR"
        and "compression" in _free_text(f),
    ),
]

# B3: the additive ranking-discriminating subset (q31-q42). Used by the eval
# report to break out a ranking-only aggregate from the prefilter-tautology bulk.
RANKING_QUERY_IDS: list[str] = [
    "q31_dollar_rate_hedges", "q32_law_of_england", "q33_called_off",
    "q34_credit_protection", "q35_sterling_overnight", "q36_jumbo_dollar_100m",
    "q37_back_to_back", "q38_positive_carry", "q39_fat_finger",
    "q40_credit_exposure", "q41_usd_novated", "q42_eur_compression",
]


# ------------------------------------------------------------------------- #
# ground-truth derivation
# ------------------------------------------------------------------------- #
def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_corpus_records(data_dir: str | None = None) -> list[dict]:
    """Load + canonicalize every corpus row (same path the index is built from)."""
    from rag.ingest import load_folder
    data_dir = data_dir or os.path.join(_repo_root(), "data")
    return list(load_folder(data_dir))


def build_ground_truth(data_dir: str | None = None) -> list[dict]:
    """Return the query set enriched with ``gt_uids`` (set) + ``n_gt`` (int)."""
    records = load_corpus_records(data_dir)
    out = []
    for q in QUERIES:
        pred: Callable = q["predicate"]
        gt = {r["row_uid"] for r in records
              if pred(r["fields"], r["table_family"])}
        out.append({**q, "gt_uids": gt, "n_gt": len(gt)})
    return out


if __name__ == "__main__":
    qs = build_ground_truth()
    print(f"{len(qs)} queries; ground-truth sizes:")
    for q in qs:
        print(f"  {q['id']:30s} |GT|={q['n_gt']:4d}  | {q['intended_filter']}")
