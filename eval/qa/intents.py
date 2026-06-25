"""Template library for verifiable extraction-QA generation.

Each :class:`IntentTemplate` is a declarative spec for a *family of questions* whose
answers are extracted from the canonicalized corpus (``rag.ontology`` field names).
There are exactly four extraction **ops** (no aggregates — no sum/count/mean/argmax/
min-max, which is where numeric hallucination is introduced, per the chat-agent KB):

  * ``lookup_field``     — a single number/date/bool/text fact of ONE row, addressed by
    a key that is **unique across the whole corpus** (e.g. a trade_id, or the
    (book, instrument_id, as_of_date) triple of a position).
  * ``list_field``       — the distinct values of one key field over a filtered set of
    rows (cardinality-capped so it stays a short, fully-enumerable list).
  * ``cell_table``       — a few named columns of a filtered set of rows, verbatim.
  * ``free_text_lookup`` — a single free-text note of one row (scored softly; ≤10%).

The facts were chosen to be **densely + unambiguously answerable** per family
(field-presence audited on the live corpus): coupon/fixed-rate (%) vs spread (bps),
notional scale + currency unit, ``csa_in_place`` / ``netting`` booleans, ISDA/CSA
terms, instrument static identifiers (ISIN/CUSIP/FIGI), positions MtM/PnL.

``execute.py`` enumerates concrete instances from these templates and applies the
keep-gates; ``generate.py`` lets the LLM phrase the deterministic ``question``
template (the gold is never taken from the LLM).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

# --------------------------------------------------------------------------- #
# predicate builders  (predicate(fields, family) -> bool)
# --------------------------------------------------------------------------- #
def eq_pred(field_name: str, value) -> Callable[[dict, str], bool]:
    """Row matches when ``str(fields[field_name]) == str(value)`` (string-exact)."""
    target = str(value)
    return lambda f, fam: str(f.get(field_name)) == target


def and_pred(*preds: Callable[[dict, str], bool]) -> Callable[[dict, str], bool]:
    return lambda f, fam: all(p(f, fam) for p in preds)


def key_pred(key_fields: tuple[str, ...], values: tuple) -> Callable[[dict, str], bool]:
    """Conjunction of equalities over a (possibly composite) key."""
    return and_pred(*[eq_pred(k, v) for k, v in zip(key_fields, values)])


# --------------------------------------------------------------------------- #
# extraction ops  (operate on the matched, canonicalized rows)
# --------------------------------------------------------------------------- #
def op_lookup_field(rows: list[dict], target_field: str):
    """Single-row scalar extraction. Caller guarantees ``len(rows) == 1``."""
    return rows[0]["fields"].get(target_field)


def op_list_field(rows: list[dict], target_field: str) -> list[str]:
    """Distinct, sorted non-null string values of ``target_field`` across rows."""
    seen: set[str] = set()
    out: list[str] = []
    for r in rows:
        v = r["fields"].get(target_field)
        if v is None or v == "":
            continue
        s = str(v)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return sorted(out)


def op_cell_table(rows: list[dict], columns: tuple[str, ...]) -> dict:
    """The named columns of ``rows`` as a flat verbatim table.

    Rows are sorted by the first column for determinism. Returns
    ``{"columns": [...], "rows": [[cell, ...], ...]}`` (cells are strings or None).
    """
    def cells(r: dict) -> list:
        return [r["fields"].get(c) for c in columns]

    body = sorted(rows, key=lambda r: str(r["fields"].get(columns[0])))
    return {
        "columns": list(columns),
        "rows": [[None if v is None else str(v) for v in cells(r)] for r in body],
    }


def op_free_text(rows: list[dict], target_field: str):
    """Single-row free-text extraction. Caller guarantees ``len(rows) == 1``."""
    return rows[0]["fields"].get(target_field)


# --------------------------------------------------------------------------- #
# the template spec
# --------------------------------------------------------------------------- #
@dataclass
class IntentTemplate:
    name: str
    op: str                      # lookup_field | list_field | cell_table | free_text_lookup
    family: str
    answer_type: str             # number | date | bool | list | table | text
    difficulty: str = "medium"
    target_field: str = ""       # lookup_field / list_field / free_text_lookup
    key_fields: tuple = ()       # unique key for lookup/free_text (in the question)
    columns: tuple = ()          # cell_table output columns (incl. the key column)
    filter_fields: tuple = ()    # list_field / cell_table grouping fields
    unit_field: str = ""         # field that supplies the unit (e.g. currency)
    unit: str = ""               # static unit (e.g. "bps", "%")
    tolerance: float = 0.0       # relative tolerance for number answers
    question: str = ""           # deterministic template (LLM rephrases this)

    # human label for the key in question text (e.g. "trade", "term sheet")
    noun: str = ""


# convenience tolerances
_REL = 1e-4   # large monetary amounts: tiny relative slack
_RATE = 1e-3  # rates / bps / pct: small absolute-ish slack (values are small)


# --------------------------------------------------------------------------- #
# 1. lookup_field — single-row number/date/bool/text by a corpus-unique key
# --------------------------------------------------------------------------- #
_LOOKUP: list[IntentTemplate] = [
    # ---- blotter (key: trade_id) ----
    IntentTemplate("lookup_blotter_notional", "lookup_field", "blotter", "number",
                   "easy", target_field="notional", key_fields=("trade_id",),
                   unit_field="currency", tolerance=_REL, noun="trade",
                   question="What is the notional of trade {trade_id}?"),
    IntentTemplate("lookup_blotter_price", "lookup_field", "blotter", "number",
                   "medium", target_field="price_or_rate", key_fields=("trade_id",),
                   tolerance=_RATE, noun="trade",
                   question="What price or rate was booked for trade {trade_id}?"),
    IntentTemplate("lookup_blotter_maturity", "lookup_field", "blotter", "date",
                   "easy", target_field="maturity_date", key_fields=("trade_id",),
                   noun="trade", question="What is the maturity date of trade {trade_id}?"),
    IntentTemplate("lookup_blotter_status", "lookup_field", "blotter", "text",
                   "easy", target_field="status", key_fields=("trade_id",),
                   noun="trade", question="What is the status of trade {trade_id}?"),
    IntentTemplate("lookup_blotter_counterparty", "lookup_field", "blotter", "text",
                   "medium", target_field="counterparty_name", key_fields=("trade_id",),
                   noun="trade", question="Who is the counterparty on trade {trade_id}?"),
    IntentTemplate("lookup_blotter_currency", "lookup_field", "blotter", "text",
                   "easy", target_field="currency", key_fields=("trade_id",),
                   noun="trade", question="What currency is trade {trade_id} in?"),

    # ---- term_sheet (key: instrument_id) ----
    IntentTemplate("lookup_ts_fixed_rate", "lookup_field", "term_sheet", "number",
                   "medium", target_field="fixed_rate", key_fields=("instrument_id",),
                   unit="%", tolerance=_RATE, noun="term sheet",
                   question="What is the fixed rate (in percent) on term sheet {instrument_id}?"),
    IntentTemplate("lookup_ts_spread", "lookup_field", "term_sheet", "number",
                   "medium", target_field="spread_bps", key_fields=("instrument_id",),
                   unit="bps", tolerance=_RATE, noun="term sheet",
                   question="What is the spread in basis points on term sheet {instrument_id}?"),
    IntentTemplate("lookup_ts_notional", "lookup_field", "term_sheet", "number",
                   "easy", target_field="notional", key_fields=("instrument_id",),
                   unit_field="currency", tolerance=_REL, noun="term sheet",
                   question="What is the notional of term sheet {instrument_id}?"),
    IntentTemplate("lookup_ts_maturity", "lookup_field", "term_sheet", "date",
                   "easy", target_field="maturity_date", key_fields=("instrument_id",),
                   noun="term sheet", question="What is the maturity date of term sheet {instrument_id}?"),
    IntentTemplate("lookup_ts_effective", "lookup_field", "term_sheet", "date",
                   "medium", target_field="effective_date", key_fields=("instrument_id",),
                   noun="term sheet", question="What is the effective date of term sheet {instrument_id}?"),
    IntentTemplate("lookup_ts_law", "lookup_field", "term_sheet", "text",
                   "medium", target_field="governing_law", key_fields=("instrument_id",),
                   noun="term sheet", question="Which law governs term sheet {instrument_id}?"),
    IntentTemplate("lookup_ts_payfreq", "lookup_field", "term_sheet", "text",
                   "medium", target_field="pay_frequency", key_fields=("instrument_id",),
                   noun="term sheet", question="What is the payment frequency of term sheet {instrument_id}?"),

    # ---- counterparty (key: counterparty_name) ----
    IntentTemplate("lookup_cp_csa", "lookup_field", "counterparty", "bool",
                   "medium", target_field="csa_in_place", key_fields=("counterparty_name",),
                   noun="counterparty", question="Is a CSA in place for {counterparty_name}?"),
    IntentTemplate("lookup_cp_netting", "lookup_field", "counterparty", "bool",
                   "medium", target_field="netting", key_fields=("counterparty_name",),
                   noun="counterparty", question="Does close-out netting apply for {counterparty_name}?"),
    IntentTemplate("lookup_cp_threshold", "lookup_field", "counterparty", "number",
                   "medium", target_field="threshold", key_fields=("counterparty_name",),
                   unit_field="base_currency", tolerance=_REL, noun="counterparty",
                   question="What is the CSA threshold for {counterparty_name}?"),
    IntentTemplate("lookup_cp_mta", "lookup_field", "counterparty", "number",
                   "medium", target_field="minimum_transfer_amount",
                   key_fields=("counterparty_name",), unit_field="base_currency",
                   tolerance=_REL, noun="counterparty",
                   question="What is the minimum transfer amount for {counterparty_name}?"),
    IntentTemplate("lookup_cp_ia", "lookup_field", "counterparty", "number",
                   "hard", target_field="independent_amount_pct",
                   key_fields=("counterparty_name",), unit="%", tolerance=_RATE,
                   noun="counterparty",
                   question="What independent amount percentage applies to {counterparty_name}?"),
    IntentTemplate("lookup_cp_agreement", "lookup_field", "counterparty", "date",
                   "medium", target_field="agreement_date", key_fields=("counterparty_name",),
                   noun="counterparty", question="What is the ISDA agreement date for {counterparty_name}?"),
    IntentTemplate("lookup_cp_isda", "lookup_field", "counterparty", "text",
                   "medium", target_field="isda_version", key_fields=("counterparty_name",),
                   noun="counterparty", question="Which ISDA Master Agreement version governs {counterparty_name}?"),
    IntentTemplate("lookup_cp_sector", "lookup_field", "counterparty", "text",
                   "easy", target_field="sector", key_fields=("counterparty_name",),
                   noun="counterparty", question="What sector is {counterparty_name} in?"),
    IntentTemplate("lookup_cp_country", "lookup_field", "counterparty", "text",
                   "easy", target_field="country", key_fields=("counterparty_name",),
                   noun="counterparty", question="In which country is {counterparty_name} domiciled?"),

    # ---- instrument (key: instrument_id) ----
    IntentTemplate("lookup_ins_isin", "lookup_field", "instrument", "text",
                   "easy", target_field="isin", key_fields=("instrument_id",),
                   noun="instrument", question="What is the ISIN of instrument {instrument_id}?"),
    IntentTemplate("lookup_ins_cusip", "lookup_field", "instrument", "text",
                   "medium", target_field="cusip", key_fields=("instrument_id",),
                   noun="instrument", question="What is the CUSIP of instrument {instrument_id}?"),
    IntentTemplate("lookup_ins_figi", "lookup_field", "instrument", "text",
                   "medium", target_field="figi", key_fields=("instrument_id",),
                   noun="instrument", question="What is the FIGI of instrument {instrument_id}?"),
    IntentTemplate("lookup_ins_exchange", "lookup_field", "instrument", "text",
                   "easy", target_field="primary_exchange", key_fields=("instrument_id",),
                   noun="instrument", question="What is the primary exchange (MIC) of instrument {instrument_id}?"),
    IntentTemplate("lookup_ins_assetclass", "lookup_field", "instrument", "text",
                   "easy", target_field="asset_class", key_fields=("instrument_id",),
                   noun="instrument", question="What asset class is instrument {instrument_id}?"),
    IntentTemplate("lookup_ins_ticker", "lookup_field", "instrument", "text",
                   "easy", target_field="ticker", key_fields=("instrument_id",),
                   noun="instrument", question="What is the ticker of instrument {instrument_id}?"),

    # ---- positions (composite key: book + instrument_id + as_of_date) ----
    IntentTemplate("lookup_pos_mv", "lookup_field", "positions", "number",
                   "medium", target_field="market_value",
                   key_fields=("book", "instrument_id", "as_of_date"),
                   unit_field="currency", tolerance=_REL, noun="position",
                   question="What is the market value of {instrument_id} in the {book} book as of {as_of_date}?"),
    IntentTemplate("lookup_pos_upnl", "lookup_field", "positions", "number",
                   "hard", target_field="unrealized_pnl",
                   key_fields=("book", "instrument_id", "as_of_date"),
                   unit_field="currency", tolerance=_REL, noun="position",
                   question="What is the unrealized PnL of {instrument_id} in the {book} book as of {as_of_date}?"),
    IntentTemplate("lookup_pos_qty", "lookup_field", "positions", "number",
                   "medium", target_field="quantity",
                   key_fields=("book", "instrument_id", "as_of_date"),
                   tolerance=_REL, noun="position",
                   question="What quantity of {instrument_id} is held in the {book} book as of {as_of_date}?"),
]

# --------------------------------------------------------------------------- #
# 2. list_field — distinct key values over a filtered set (cardinality-capped)
# --------------------------------------------------------------------------- #
_LIST: list[IntentTemplate] = [
    IntentTemplate("list_ts_by_product_ccy", "list_field", "term_sheet", "list",
                   "medium", target_field="instrument_id",
                   filter_fields=("product", "currency"), noun="term sheet",
                   question="List the instrument IDs of all {product} term sheets denominated in {currency}."),
    IntentTemplate("list_ts_by_law_ccy", "list_field", "term_sheet", "list",
                   "hard", target_field="instrument_id",
                   filter_fields=("governing_law", "currency"), noun="term sheet",
                   question="List the instrument IDs of term sheets in {currency} governed by {governing_law}."),
    IntentTemplate("list_ins_by_assetclass_exch", "list_field", "instrument", "list",
                   "medium", target_field="ticker",
                   filter_fields=("asset_class", "primary_exchange"), noun="instrument",
                   question="List the tickers of {asset_class} instruments listed on {primary_exchange}."),
    IntentTemplate("list_ins_by_sector_ccy", "list_field", "instrument", "list",
                   "medium", target_field="instrument_id",
                   filter_fields=("sector", "currency"), noun="instrument",
                   question="List the instrument IDs of {sector} instruments denominated in {currency}."),
    IntentTemplate("list_blotter_by_book_cpty_date", "list_field", "blotter", "list",
                   "hard", target_field="trade_id",
                   filter_fields=("book", "counterparty_name", "trade_date"), noun="trade",
                   question="List the trade IDs booked in {book} facing {counterparty_name} on {trade_date}."),
    IntentTemplate("list_pos_by_book_date", "list_field", "positions", "list",
                   "hard", target_field="instrument_id",
                   filter_fields=("book", "as_of_date"), noun="position",
                   question="List the instrument IDs held in the {book} book as of {as_of_date}."),
]

# --------------------------------------------------------------------------- #
# 3. cell_table — named columns of a filtered set, verbatim (cardinality-capped)
# --------------------------------------------------------------------------- #
_TABLE: list[IntentTemplate] = [
    IntentTemplate("table_ts_by_product_ccy", "cell_table", "term_sheet", "table",
                   "hard", columns=("instrument_id", "fixed_rate", "maturity_date"),
                   filter_fields=("product", "currency"), noun="term sheet",
                   question=("For all {product} term sheets in {currency}, give the instrument ID, "
                             "fixed rate and maturity date of each.")),
    IntentTemplate("table_ins_by_assetclass_exch", "cell_table", "instrument", "table",
                   "hard", columns=("instrument_id", "isin", "ticker"),
                   filter_fields=("asset_class", "primary_exchange"), noun="instrument",
                   question=("For all {asset_class} instruments on {primary_exchange}, give the "
                             "instrument ID, ISIN and ticker of each.")),
    IntentTemplate("table_pos_by_book_date", "cell_table", "positions", "table",
                   "hard", columns=("instrument_id", "market_value", "unrealized_pnl"),
                   filter_fields=("book", "as_of_date"), noun="position",
                   question=("For the {book} book as of {as_of_date}, give the instrument ID, "
                             "market value and unrealized PnL of each position.")),
]

# --------------------------------------------------------------------------- #
# 4. free_text_lookup — single free-text note of one row (soft scoring; ≤10%)
# --------------------------------------------------------------------------- #
_FREE_TEXT: list[IntentTemplate] = [
    IntentTemplate("ft_blotter_comment", "free_text_lookup", "blotter", "text",
                   "medium", target_field="comments", key_fields=("trade_id",),
                   noun="trade", question="What comment is recorded for trade {trade_id}?"),
    IntentTemplate("ft_pos_commentary", "free_text_lookup", "positions", "text",
                   "hard", target_field="desk_commentary",
                   key_fields=("book", "instrument_id", "as_of_date"), noun="position",
                   question=("What desk commentary is recorded for {instrument_id} in the {book} book "
                             "as of {as_of_date}?")),
    IntentTemplate("ft_cp_clause", "free_text_lookup", "counterparty", "text",
                   "hard", target_field="clause_text", key_fields=("counterparty_name",),
                   noun="counterparty", question="What does the CSA clause for {counterparty_name} say?"),
]

TEMPLATES: list[IntentTemplate] = _LOOKUP + _LIST + _TABLE + _FREE_TEXT
TEMPLATES_BY_NAME: dict[str, IntentTemplate] = {t.name: t for t in TEMPLATES}

OPS = ("lookup_field", "list_field", "cell_table", "free_text_lookup")

__all__ = [
    "IntentTemplate", "TEMPLATES", "TEMPLATES_BY_NAME", "OPS",
    "eq_pred", "and_pred", "key_pred",
    "op_lookup_field", "op_list_field", "op_cell_table", "op_free_text",
]
