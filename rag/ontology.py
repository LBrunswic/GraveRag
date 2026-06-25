"""Finance/legal ontology + column canonicalization for the TabCL RAG core.

Source of truth for column-name canonicalization is the synthetic-corpus
generator's ``SYNONYMS`` map (``scripts/gen_synthetic_corpus.py``). We *load it
dynamically* from that file when available (so this module never drifts from the
generator), and fall back to a vendored copy if the script cannot be imported
(e.g. when ``rag/`` is shipped standalone in Sprint 6).

The ontology groups canonical fields into the five trading-floor *table families*
documented in ``data/MANIFEST.md`` (blotter, term_sheet, positions, counterparty,
instrument) plus two SEC-EDGAR families. Canonicalization is **family-aware**: the
raw header ``lei`` means ``lei`` in the counterparty register but ``counterparty_lei``
in a blotter, so we resolve synonyms within the detected family's field set.
"""
from __future__ import annotations

import importlib.util
import os
import re
from typing import Optional

# --------------------------------------------------------------------------- #
# 1. SYNONYMS map (dynamic load from the generator, vendored fallback)
# --------------------------------------------------------------------------- #
_GEN_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts", "gen_synthetic_corpus.py",
)

# Vendored fallback copy of the generator's SYNONYMS (kept in sync manually).
_VENDORED_SYNONYMS = {
    "trade_id": ["trade_id", "Trade ID", "deal_ref", "TradeReference"],
    "trade_timestamp": ["trade_timestamp", "Timestamp", "exec_time"],
    "trade_date": ["trade_date", "Trade Date", "dealt_date", "TradeDt"],
    "book": ["book", "Desk", "Book", "trading_book"],
    "trader": ["trader", "Trader", "dealer", "trader_id"],
    "instrument_type": ["instrument_type", "Product Type", "asset_type", "instr_type"],
    "instrument_id": ["instrument_id", "Instrument ID", "instr_ref", "term_sheet_ref"],
    "direction": ["direction", "Side", "buy_sell", "pay_receive"],
    "notional": ["notional", "Notional", "Nominal", "Notional Amount", "face_amount"],
    "currency": ["currency", "Ccy", "CCY", "Currency"],
    "price_or_rate": ["price_or_rate", "Price/Rate", "rate", "level"],
    "counterparty_name": ["counterparty_name", "Counterparty", "cpty", "Counterparty Name"],
    "counterparty_lei": ["counterparty_lei", "Cpty LEI", "lei", "Counterparty LEI"],
    "lei": ["lei", "LEI", "legal_entity_id"],
    "isin": ["isin", "ISIN", "ISIN Code", "isin_code"],
    "cusip": ["cusip", "CUSIP", "Cusip"],
    "figi": ["figi", "FIGI", "bbg_figi"],
    "maturity_date": ["maturity_date", "Maturity", "Maturity Date", "mat_dt", "expiry"],
    "status": ["status", "Status", "trade_status"],
    "comments": ["comments", "Comments", "notes", "remark"],
    "product": ["product", "Product", "instrument", "prod_type"],
    "effective_date": ["effective_date", "Effective Date", "start_date"],
    "tenor": ["tenor", "Tenor", "term"],
    "fixed_rate": ["fixed_rate", "Fixed Rate", "fixed_leg_rate"],
    "coupon": ["coupon", "Coupon", "coupon_rate"],
    "float_index": ["float_index", "Float Index", "floating_index", "ref_rate"],
    "spread_bps": ["spread_bps", "Spread (bps)", "spread", "margin_bps"],
    "fixed_daycount": ["fixed_daycount", "Fixed Day Count", "fixed_dcc"],
    "float_daycount": ["float_daycount", "Float Day Count", "float_dcc"],
    "pay_frequency": ["pay_frequency", "Payment Frequency", "freq", "pay_freq"],
    "bus_day_convention": ["bus_day_convention", "Business Day Convention", "bdc"],
    "governing_law": ["governing_law", "Governing Law", "law"],
    "as_of_date": ["as_of_date", "As Of Date", "cob_date", "valuation_date"],
    "quantity": ["quantity", "Quantity", "qty"],
    "market_value": ["market_value", "Market Value", "MtM", "mtm_value"],
    "unrealized_pnl": ["unrealized_pnl", "Unrealized PnL", "uPnL", "unreal_pl"],
    "realized_pnl": ["realized_pnl", "Realized PnL", "rPnL"],
    "dv01": ["dv01", "DV01", "pv01"],
    "cs01": ["cs01", "CS01"],
    "delta": ["delta", "Delta"],
    "desk_commentary": ["desk_commentary", "Desk Commentary", "comment"],
    "counterparty_id": ["counterparty_id", "Cpty ID", "cp_id"],
    "parent": ["parent", "Parent", "parent_entity"],
    "country": ["country", "Country", "domicile"],
    "sector": ["sector", "Sector", "industry"],
    "internal_rating": ["internal_rating", "Internal Rating", "rating"],
    "isda_version": ["isda_version", "ISDA Version", "isda"],
    "agreement_date": ["agreement_date", "Agreement Date", "isda_date"],
    "csa_in_place": ["csa_in_place", "CSA In Place", "csa_flag"],
    "threshold": ["threshold", "Threshold", "csa_threshold"],
    "minimum_transfer_amount": ["minimum_transfer_amount", "MTA", "min_transfer_amt"],
    "independent_amount_pct": ["independent_amount_pct", "Independent Amount (%)", "ia_pct"],
    "base_currency": ["base_currency", "Base Currency", "base_ccy"],
    "eligible_collateral": ["eligible_collateral", "Eligible Collateral", "collateral"],
    "netting": ["netting", "Netting", "close_out_netting"],
    "clause_text": ["clause_text", "Clause Text", "csa_terms", "para13"],
    "ticker": ["ticker", "Ticker", "symbol"],
    "asset_class": ["asset_class", "Asset Class", "assetclass"],
    "primary_exchange": ["primary_exchange", "Primary Exchange", "mic", "exchange"],
    "issuer_lei": ["issuer_lei", "Issuer LEI", "issuer"],
}


def _load_synonyms() -> dict[str, list[str]]:
    try:
        spec = importlib.util.spec_from_file_location("_gen_corpus", _GEN_PATH)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            syn = getattr(mod, "SYNONYMS", None)
            if isinstance(syn, dict) and syn:
                return syn
    except Exception:
        pass
    return _VENDORED_SYNONYMS


SYNONYMS: dict[str, list[str]] = _load_synonyms()

# Synonyms for the real-data families onboarded on top of the synthetic corpus
# (fund-fee, GLEIF entity register, CUAD/MAUD legal, jargon glossary). Kept HERE —
# not in the synthetic generator's SYNONYMS — so the generator stays about synthetic
# data only. Identity headers (e.g. ``expense_ratio``) already self-map via
# ``_build_family_revmaps`` (``SYNONYMS.get(canon, [canon])``); we only add aliases
# where a raw header differs from its canonical name.
EXTRA_SYNONYMS: dict[str, list[str]] = {
    # let the CFTC glossary (term/definition) and the slang map (slang/meaning) share
    # one ``glossary`` family.
    "term": ["term", "slang", "acronym", "abbreviation"],
    "definition": ["definition", "meaning", "expansion"],
}
for _ek, _ev in EXTRA_SYNONYMS.items():
    SYNONYMS.setdefault(_ek, _ev)

# --------------------------------------------------------------------------- #
# 2. Table families -> canonical field sets (from the generator builders)
# --------------------------------------------------------------------------- #
FAMILY_FIELDS: dict[str, list[str]] = {
    "blotter": [
        "trade_id", "trade_timestamp", "trade_date", "book", "trader",
        "instrument_type", "instrument_id", "direction", "notional", "currency",
        "price_or_rate", "counterparty_name", "counterparty_lei", "isin", "cusip",
        "maturity_date", "status", "comments",
    ],
    "term_sheet": [
        "instrument_id", "isin", "cusip", "product", "trade_date", "effective_date",
        "maturity_date", "tenor", "notional", "currency", "fixed_rate", "coupon",
        "float_index", "spread_bps", "fixed_daycount", "float_daycount",
        "pay_frequency", "bus_day_convention", "governing_law", "counterparty_name",
        "counterparty_lei",
    ],
    "positions": [
        "as_of_date", "book", "instrument_id", "currency", "quantity", "notional",
        "market_value", "unrealized_pnl", "realized_pnl", "dv01", "cs01", "delta",
        "desk_commentary",
    ],
    "counterparty": [
        "counterparty_id", "counterparty_name", "lei", "parent", "country", "sector",
        "internal_rating", "isda_version", "agreement_date", "governing_law",
        "csa_in_place", "threshold", "minimum_transfer_amount",
        "independent_amount_pct", "base_currency", "eligible_collateral", "netting",
        "clause_text",
    ],
    "instrument": [
        "instrument_id", "ticker", "isin", "cusip", "figi", "asset_class", "sector",
        "primary_exchange", "currency", "issuer_lei",
    ],
    # --- real-data families onboarded on the trading-floor corpus (2026-06-25) --- #
    # SEC mutual-fund fee table (one row per fund share-class; fees are decimals).
    "fund_fee": [
        "fund_id", "fund_name", "share_class", "expense_ratio", "management_fee",
        "distribution_12b1_fee", "other_expenses", "net_expense_ratio", "fee_waiver",
        "expense_example_1yr", "max_sales_charge",
    ],
    # GLEIF LEI register (one row per legal entity).
    "entity": [
        "lei", "legal_name", "jurisdiction", "legal_form", "entity_status",
        "registration_status", "headquarters_country", "legal_address_country",
        "parent_lei", "registration_date", "next_renewal_date",
    ],
    # CUAD contract clauses (one row per contract x clause-category; clause_text free).
    "legal_clause": [
        "contract_id", "contract_title", "clause_category", "clause_text",
        "governing_law",
    ],
    # MAUD merger-agreement deal points (one row per agreement x deal-point).
    "deal_point": [
        "agreement_id", "deal_point", "answer", "clause_text", "governing_law",
    ],
    # CFTC glossary + hand-authored slang map (term -> definition lexicon).
    "glossary": [
        "term", "definition", "source", "register",
    ],
}

# Hint: sheet-name keywords -> family (tiebreaker only; header overlap dominates).
# NB: matched as a substring of the normalized (alnum-only) sheet name, so e.g.
# "cuad_clauses" -> "cuadclauses" matches both "cuad" and "clause".
SHEET_NAME_HINTS = {
    "blotter": "blotter", "termsheet": "term_sheet", "term": "term_sheet",
    "position": "positions", "pnl": "positions", "counterpart": "counterparty",
    "isda": "counterparty", "csa": "counterparty", "instrument": "instrument",
    "static": "instrument",
    # real-data families
    "fundfee": "fund_fee", "fee": "fund_fee",
    "entityregister": "entity", "gleif": "entity",
    "cuad": "legal_clause", "clause": "legal_clause",
    "maud": "deal_point", "dealpoint": "deal_point",
    "glossary": "glossary", "cftc": "glossary", "slang": "glossary",
}

# --------------------------------------------------------------------------- #
# 3. Field typing
# --------------------------------------------------------------------------- #
DATE_FIELDS = {
    "trade_date", "maturity_date", "effective_date", "agreement_date",
    "as_of_date", "trade_timestamp",
    # entity register
    "registration_date", "next_renewal_date",
}
NUMERIC_FIELDS = {
    "notional", "market_value", "threshold", "minimum_transfer_amount", "quantity",
    "price_or_rate", "fixed_rate", "coupon", "spread_bps", "dv01", "cs01", "delta",
    "unrealized_pnl", "realized_pnl", "independent_amount_pct",
    # fund-fee table (all decimals except expense_example_1yr, which is USD dollars)
    "expense_ratio", "management_fee", "distribution_12b1_fee", "other_expenses",
    "net_expense_ratio", "fee_waiver", "expense_example_1yr", "max_sales_charge",
}
CURRENCY_FIELDS = {"currency", "base_currency"}
FREE_TEXT_FIELDS = {"comments", "desk_commentary", "clause_text", "definition"}

# --------------------------------------------------------------------------- #
# 4. Normalization + reverse synonym maps (family-aware)
# --------------------------------------------------------------------------- #
def normalize_header(name: str) -> str:
    """Casing/separator-insensitive key: lowercase, drop non-alphanumerics."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _build_family_revmaps() -> dict[str, dict[str, str]]:
    revmaps: dict[str, dict[str, str]] = {}
    for fam, fields in FAMILY_FIELDS.items():
        rm: dict[str, str] = {}
        for canon in fields:
            for syn in SYNONYMS.get(canon, [canon]):
                key = normalize_header(syn)
                # First mapping wins; collisions within a family are logged below.
                if key in rm and rm[key] != canon:
                    # Prefer the canonical whose own name matches the key exactly.
                    if normalize_header(canon) == key:
                        rm[key] = canon
                else:
                    rm.setdefault(key, canon)
        revmaps[fam] = rm
    return revmaps


FAMILY_REVMAP: dict[str, dict[str, str]] = _build_family_revmaps()

# Global (family-agnostic) reverse map, used when no family is confidently
# detected. Ambiguous keys resolve to the canonical whose own name matches.
GLOBAL_REVMAP: dict[str, str] = {}
for _canon, _syns in SYNONYMS.items():
    for _s in _syns:
        _k = normalize_header(_s)
        if _k not in GLOBAL_REVMAP or normalize_header(_canon) == _k:
            GLOBAL_REVMAP[_k] = _canon


def detect_family(headers: list[str], sheet_name: str = "") -> tuple[str, float]:
    """Score each family by fraction of headers that map to one of its fields.

    Returns ``(family, score)``. ``score`` is the fraction of input headers that
    canonicalized within the winning family. Sheet-name hints break near-ties.
    """
    norm = [normalize_header(h) for h in headers]
    norm = [h for h in norm if h]
    if not norm:
        return ("unknown", 0.0)
    scores: dict[str, float] = {}
    for fam, rm in FAMILY_REVMAP.items():
        hits = sum(1 for h in norm if h in rm)
        scores[fam] = hits / len(norm)
    best_fam = max(scores, key=scores.get)
    best = scores[best_fam]
    # Sheet-name hint: bump a hinted family if it is within 0.15 of the best.
    sn = normalize_header(sheet_name)
    for kw, fam in SHEET_NAME_HINTS.items():
        if kw in sn and scores.get(fam, 0.0) >= best - 0.15:
            return (fam, scores.get(fam, 0.0))
    return (best_fam, best)


def canonicalize_headers(headers: list[str], family: str) -> dict[str, str]:
    """Map each raw header -> canonical field name for the given family.

    Falls back to the global map, then to a normalized snake-case of the raw
    header when nothing matches (so unknown columns are still carried, typed as
    free text and available in provenance).
    """
    rm = FAMILY_REVMAP.get(family, {})
    out: dict[str, str] = {}
    seen: set[str] = set()
    for h in headers:
        key = normalize_header(h)
        canon = rm.get(key) or GLOBAL_REVMAP.get(key)
        if canon is None:
            canon = "x_" + (key or "col")
        # Avoid two raw headers collapsing onto the same canonical in one sheet.
        if canon in seen:
            canon = canon + "_2"
        seen.add(canon)
        out[h] = canon
    return out


# --------------------------------------------------------------------------- #
# 5. SEC-EDGAR families (identity-mapped; detected by filename / column set)
# --------------------------------------------------------------------------- #
EDGAR_FIELDS = {
    "edgar_submissions": ["adsh", "cik", "name", "sic", "countryba", "stprba",
                          "cityba", "form", "period", "fy", "fp", "filed", "accepted"],
    "edgar_facts": ["adsh", "tag", "version", "ddate", "qtrs", "uom", "segments",
                    "coreg", "value", "footnote"],
}


def detect_edgar_family(headers: list[str], filename: str = "") -> Optional[str]:
    norm = {normalize_header(h) for h in headers}
    fn = filename.lower()
    if "submission" in fn or {"adsh", "cik", "form"} <= norm:
        return "edgar_submissions"
    if "numeric" in fn or "fact" in fn or {"adsh", "tag", "value", "uom"} <= norm:
        return "edgar_facts"
    return None


# --------------------------------------------------------------------------- #
# 6. LanceDB scalar (typed) column spec — union across families
# --------------------------------------------------------------------------- #
# Categorical / id string columns we expose as filterable scalars.
STR_SCALAR_COLS = [
    "currency", "instrument", "instrument_type", "product", "status", "direction",
    "book", "counterparty_name", "counterparty_lei", "governing_law", "isda_version",
    "asset_class", "sector", "internal_rating", "country", "isin", "cusip",
    "instrument_id", "tenor", "ticker", "float_index", "company_name", "form", "fp",
    "tag", "uom",
    # entity (GLEIF) + legal (CUAD/MAUD) categoricals (2026-06-25 real families)
    "lei", "jurisdiction", "legal_form", "entity_status", "registration_status",
    "headquarters_country", "clause_category", "deal_point",
]
FLOAT_SCALAR_COLS = [
    "notional", "market_value", "price_or_rate", "fixed_rate", "spread_bps",
    "coupon", "quantity", "dv01", "threshold", "independent_amount_pct", "value_num",
    # fund-fee numerics: decimals (uom=pure) except expense_example_1yr (USD dollars)
    "expense_ratio", "management_fee", "net_expense_ratio", "distribution_12b1_fee",
    "expense_example_1yr", "fee_waiver",
]
# ISO-date string columns (lexical range filters work on 'YYYY-MM-DD').
DATE_SCALAR_COLS = [
    "maturity_date", "effective_date", "trade_date", "as_of_date", "agreement_date",
    # entity register (GLEIF) -- verified ISO 'YYYY-MM-DD', lexically sortable
    "registration_date", "next_renewal_date",
]
INT_SCALAR_COLS = ["maturity_year", "fy"]

# Columns worth a dedicated scalar index for fast .where() prefiltering.
SCALAR_INDEX_COLS = [
    "currency", "instrument", "status", "book", "governing_law", "table_family",
    "table_id", "notional", "maturity_date", "maturity_year", "isin",
    # highest-value prefilters from the new real families (kept lean)
    "expense_ratio", "entity_status", "jurisdiction", "clause_category",
]


def normalize_currency(v) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip().upper()
    if re.fullmatch(r"[A-Z]{3}", s):
        return s
    return None


def normalize_instrument_kind(v) -> Optional[str]:
    """Normalize instrument_type / product into a comparable code (uppercased)."""
    if v is None:
        return None
    s = str(v).strip().upper().replace(" ", "_")
    return s or None
