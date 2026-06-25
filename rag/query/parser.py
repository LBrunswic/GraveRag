"""Free-text query -> structured {filters, semantic_string}.

Two-stage, **regex-first** (Sprint-5 rework):
  1. A deterministic **regex/heuristic** pass OWNS every precision-critical filter
     embeddings are bad at — currency codes, instrument kind ("interest-rate swap"
     -> IRS), maturity year ("maturing in 2027"), numeric thresholds ("over 50M"),
     **float index (SONIA/SOFR/EURIBOR/€STR/...)**, governing law, status, and
     explicit identifiers (ISIN/CUSIP/instrument_id). These are authoritative.
  2. A local **Ollama llama3.2:3b** call is invoked **only as a fallback** — when
     the regex pass found *nothing* (a thin / purely-semantic query). When it runs
     it may add only **low-priority soft categoricals** (counterparty, governing
     law, status, book, sector, rating) and a cleaned semantic string; it is never
     allowed to emit the precision-critical fields and its categoricals are pinned
     to ``priority 0`` so they relax FIRST. This removes the Sprint-4 failure mode
     where the 3B model inferred ``book=RATES`` for "rate swaps" and silently
     excluded term sheets (which have a null ``book``).

Rationale for regex-first: it (a) eliminates the over-constraining LLM filters,
and (b) cuts query latency dramatically — the Ollama 3B structured call is the
dominant ~7-14 s term, so most queries (which carry a currency/instrument/etc.)
now skip it entirely and parse in well under a millisecond.

Regex results always win on conflicts. If Ollama is unavailable the regex pass
alone still yields a usable structured query (graceful degradation).
"""
from __future__ import annotations

import json
import re
from typing import Optional, Union

from pydantic import BaseModel

OLLAMA_MODEL = "llama3.2:3b"

# Canonical filterable fields + the controlled vocab we map onto.
CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD"]
INSTRUMENT_KINDS = ["IRS", "BASIS_SWAP", "CDS", "FX_SPOT", "FX_FWD", "BOND",
                    "EQUITY", "OPTION", "FIXED_BOND", "FRN"]
STATUSES = ["NEW", "CONFIRMED", "SETTLED", "AMENDED", "CANCELLED"]
BOOKS = ["RATES", "CREDIT", "FX", "EQ", "GOVT", "COMMOD"]
# Float-rate reference indices present in the corpus (+ a couple of aliases the
# parser should still recognise even if absent, so the soft filter can relax).
FLOAT_INDICES = ["SOFR", "EURIBOR", "SONIA", "TONA", "SARON", "CORRA", "BBSW",
                 "ESTR", "TONAR", "AONIA"]

# Relaxation priority (higher = kept longest when soft-relaxing on empty results).
_PRIORITY = {
    "instrument": 5, "currency": 4, "float_index": 4, "maturity_year": 3,
    "maturity_date": 3, "tenor": 3, "notional": 2, "governing_law": 2, "status": 1,
    "book": 1, "counterparty_name": 1, "isin": 4, "cusip": 4, "instrument_id": 4,
    # real-data families (fund-fee numerics, GLEIF jurisdiction, CUAD clause cat.)
    "expense_ratio": 2, "management_fee": 2, "net_expense_ratio": 2,
    "jurisdiction": 3, "clause_category": 3, "entity_status": 1,
}

# Fields the regex pass OWNS. If the regex pass found at least one of these, the
# query is "covered" and the LLM fallback is skipped entirely (regex-first).
_PRECISION_FIELDS = {
    "currency", "instrument", "notional", "maturity_year", "maturity_date",
    "tenor", "float_index", "governing_law", "status", "isin", "cusip",
    "instrument_id",
    # real-data families
    "expense_ratio", "management_fee", "net_expense_ratio",
    "jurisdiction", "clause_category", "entity_status",
}
# Soft categoricals the LLM fallback is allowed to add (everything else it emits
# is dropped). These are pinned to priority 0 so they relax before any regex
# filter — they can never over-constrain a result set.
_LLM_ALLOWED_FIELDS = {
    "counterparty_name", "governing_law", "status", "book", "sector",
    "internal_rating", "isda_version", "asset_class",
}


class QueryFilter(BaseModel):
    field: str
    op: str          # = != > < >= <= contains
    value: Union[str, float, int]
    priority: int = 1


class ParsedQuery(BaseModel):
    filters: list[QueryFilter] = []
    semantic_string: str = ""
    raw_query: str = ""
    # provenance: was the (slow) Ollama LLM fallback actually invoked?
    used_llm: bool = False


# --------------------------------------------------------------------------- #
# Pydantic schema for the LLM (kept simple for a 3B model)
# --------------------------------------------------------------------------- #
class _LLMFilter(BaseModel):
    field: str
    op: str
    value: str


class _LLMParse(BaseModel):
    filters: list[_LLMFilter]
    semantic_string: str


# --------------------------------------------------------------------------- #
# Regex / heuristic pass
# --------------------------------------------------------------------------- #
_MULT = {"k": 1e3, "m": 1e6, "mm": 1e6, "mn": 1e6, "bn": 1e9, "b": 1e9,
         "thousand": 1e3, "million": 1e6, "billion": 1e9}
_NUM_RE = re.compile(
    r"(?P<num>\d[\d,]*\.?\d*)\s*(?P<suf>k|mm|mn|m|bn|b|thousand|million|billion)?",
    re.I)
_THRESH_RE = re.compile(
    r"(?P<dir>over|above|greater than|more than|>=|>|at least|under|below|less than|<=|<|"
    r"exactly|equal to|=)\s*(?P<rest>(?:usd|eur|gbp|jpy|chf|cad|aud|\$|€|£)?\s*"
    r"\d[\d,]*\.?\d*\s*(?:k|mm|mn|m|bn|b|thousand|million|billion)?)", re.I)
# Tenor: "10Y" / "10-year" / "10 yr" / "30-year" -> canonical "<n>Y" (matches the
# serialized `tenor: 10Y` scalar). Pinned to a 1-2 digit number immediately
# followed by a year unit so it can't capture a 4-digit year ("2027"), a notional
# ("50M"), or a bare count ("10 million") — see the q01/q10/q11 negative checks.
_TENOR_RE = re.compile(r"\b(\d{1,2})\s*-?\s*(?:y|yr|yrs|year|years)\b", re.I)


def _parse_amount(text: str) -> Optional[float]:
    m = _NUM_RE.search(text.replace(",", ""))
    if not m:
        return None
    val = float(m.group("num").replace(",", ""))
    suf = (m.group("suf") or "").lower()
    if suf:
        val *= _MULT.get(suf, 1.0)
    return val


_OP_MAP = {
    "over": ">", "above": ">", "greater than": ">", "more than": ">", ">": ">",
    "at least": ">=", ">=": ">=", "under": "<", "below": "<", "less than": "<",
    "<": "<", "<=": "<=", "exactly": "=", "equal to": "=", "=": "=",
}

# instrument-kind phrase -> canonical code (longest / most-specific phrases first)
_INSTRUMENT_PHRASES = [
    ("interest rate swap", "IRS"), ("interest-rate swap", "IRS"),
    ("ir swap", "IRS"), ("irs", "IRS"), ("rates swap", "IRS"),
    ("rate swap", "IRS"),
    ("basis swap", "BASIS_SWAP"),
    ("credit default swap", "CDS"), ("cds", "CDS"),
    ("fx forward", "FX_FWD"), ("fx fwd", "FX_FWD"), ("fx spot", "FX_SPOT"),
    ("floating rate note", "FRN"), ("frn", "FRN"),
    ("fixed-rate bond", "FIXED_BOND"), ("fixed rate bond", "FIXED_BOND"),
    ("fixed bond", "FIXED_BOND"),
    ("bond", "BOND"), ("equity", "EQUITY"), ("option", "OPTION"),
]

# --- real-data families (fund-fee / GLEIF entity / CUAD legal) --------------- #
# Fee / expense-ratio terms -> the float scalar a threshold applies to. Values are
# stored as FRACTIONS in the corpus (expense_ratio 0.0105 == 1.05%), so a percent
# input is divided by 100 (bps by 10000). Most-specific phrase first.
_FEE_PHRASES = [
    ("net expense ratio", "net_expense_ratio"),
    ("net expenses", "net_expense_ratio"),
    ("management fee", "management_fee"),
    ("mgmt fee", "management_fee"),
    ("gross expense ratio", "expense_ratio"),
    ("total expense ratio", "expense_ratio"),
    ("expense ratio", "expense_ratio"),
]
# Percent-aware threshold: "over 1.5%", "below 0.5 percent", "under 75 bps".
_PCT_THRESH_RE = re.compile(
    r"(?P<dir>over|above|greater than|more than|>=|>|at least|under|below|less than|<=|<|"
    r"exactly|equal to|=)\s*(?P<num>\d[\d,]*\.?\d*)\s*(?P<unit>%|percent|pct|bps|bp)?", re.I)

# GLEIF entity jurisdiction: ISO-3166-2 codes ("US-DE" == Delaware). Only fired
# when an incorporation/domicile cue is present so it cannot clobber a trading
# query, and "<state> law" still routes to governing_law (matched earlier).
_JURIS_CUE_RE = re.compile(
    r"incorporat|domicil|jurisdiction|registered\s+in|based\s+in|headquarter", re.I)
_JURISDICTIONS = [
    ("delaware", "US-DE"), ("new york", "US-NY"), ("new jersey", "US-NJ"),
    ("pennsylvania", "US-PA"), ("massachusetts", "US-MA"), ("washington", "US-WA"),
    ("louisiana", "US-LA"), ("mississippi", "US-MS"),
    ("united kingdom", "GB"), ("germany", "DE"), ("france", "FR"),
]
# CUAD clause categories -> exact stored value. Curated to distinctive legal-clause
# phrases (generic ones like Effective/Expiration Date, Parties, Governing Law are
# deliberately excluded so they cannot mis-fire on trading/term-sheet queries).
_CLAUSE_CATEGORIES = [
    "Termination For Convenience", "Post-Termination Services", "Anti-Assignment",
    "Change Of Control", "Non-Compete", "Non-Disparagement", "Exclusivity",
    "Audit Rights", "Cap On Liability", "Uncapped Liability", "Liquidated Damages",
    "Most Favored Nation", "Minimum Commitment", "License Grant",
    "Ip Ownership Assignment", "Revenue/Profit Sharing", "Warranty Duration",
    "Source Code Escrow", "Price Restrictions", "Renewal Term", "Volume Restriction",
]


def _regex_pass(q: str) -> tuple[list[QueryFilter], dict]:
    ql = q.lower()
    filters: list[QueryFilter] = []
    found: dict = {}

    # currency
    for c in CURRENCIES:
        if re.search(rf"\b{c.lower()}\b", ql):
            filters.append(QueryFilter(field="currency", op="=", value=c,
                                       priority=_PRIORITY["currency"]))
            found["currency"] = c
            break

    # instrument kind (first matching phrase)
    for phrase, code in _INSTRUMENT_PHRASES:
        if phrase in ql:
            filters.append(QueryFilter(field="instrument", op="=", value=code,
                                       priority=_PRIORITY["instrument"]))
            found["instrument"] = code
            break

    # fee / expense-ratio threshold (fund-fee family). Values stored as FRACTIONS,
    # so percent inputs are /100 (bps /10000). Runs BEFORE the notional block and
    # suppresses it so "<fee> over X%" routes to the fee scalar, not notional.
    fee_field = None
    for phrase, fld in _FEE_PHRASES:
        if phrase in ql:
            fee_field = fld
            break
    if fee_field:
        mp = _PCT_THRESH_RE.search(ql)
        if mp:
            op = _OP_MAP.get(mp.group("dir").lower().strip(), ">")
            num = float(mp.group("num").replace(",", ""))
            unit = (mp.group("unit") or "").lower()
            if unit in ("bps", "bp"):
                val = num / 1e4
            elif unit in ("%", "percent", "pct") or num >= 1:
                val = num / 100.0          # percent -> stored fraction
            else:
                val = num                  # bare fraction (<1, no unit) as-is
            filters.append(QueryFilter(field=fee_field, op=op, value=val,
                                       priority=_PRIORITY[fee_field]))
            found[fee_field] = (op, val)

    # notional / amount threshold (suppressed when a fee threshold already owns it)
    mt = _THRESH_RE.search(ql)
    if not fee_field and mt and ("notional" in ql or "amount" in ql or "nominal" in ql
               or "over" in ql or "above" in ql or "under" in ql
               or ">" in ql or "<" in ql or "more than" in ql or "less than" in ql):
        op = _OP_MAP.get(mt.group("dir").lower().strip(), ">")
        amt = _parse_amount(mt.group("rest"))
        if amt is not None:
            filters.append(QueryFilter(field="notional", op=op, value=amt,
                                       priority=_PRIORITY["notional"]))
            found["notional"] = (op, amt)

    # maturity / expiry year
    my = re.search(r"(?:matur\w*|expir\w*|due)\D{0,12}(\b(?:19|20)\d{2}\b)", ql)
    if not my:
        my = re.search(r"\bin\s+((?:19|20)\d{2})\b", ql)
    if my:
        yr = int(my.group(1))
        filters.append(QueryFilter(field="maturity_year", op="=", value=yr,
                                   priority=_PRIORITY["maturity_year"]))
        found["maturity_year"] = yr

    # tenor ("10Y" / "10-year" / "30y"); precision-critical, lives on term sheets.
    # Canonicalized to "<n>Y" (no leading zero, uppercase Y) to equal the stored
    # `tenor` scalar / serialized "tenor: 10Y".
    tn = _TENOR_RE.search(ql)
    if tn:
        tenor_val = f"{int(tn.group(1))}Y"
        filters.append(QueryFilter(field="tenor", op="=", value=tenor_val,
                                   priority=_PRIORITY["tenor"]))
        found["tenor"] = tenor_val

    # float-rate reference index (precision-critical; mostly lives on term sheets)
    fi = None
    if re.search(r"€\s*str|\bestr\b|\beuro\s*short[- ]?term\s*rate\b", ql):
        fi = "ESTR"
    else:
        for idx in FLOAT_INDICES:
            if re.search(rf"\b{idx.lower()}\b", ql):
                fi = idx
                break
    if fi:
        filters.append(QueryFilter(field="float_index", op="=", value=fi,
                                   priority=_PRIORITY["float_index"]))
        found["float_index"] = fi

    # status ("new" must not be the "New" of "New York law")
    for s in STATUSES:
        pat = r"\bnew\b(?!\s+york)" if s == "NEW" else rf"\b{s.lower()}\b"
        if re.search(pat, ql):
            filters.append(QueryFilter(field="status", op="=", value=s,
                                       priority=_PRIORITY["status"]))
            found["status"] = s
            break

    # governing law (contains-match so it works on "English law" / counterparty rows)
    _LAWS = [("english law", "English"), ("new york law", "New York"),
             ("ny law", "New York"), ("japanese law", "Japanese"),
             ("french law", "French")]
    for phrase, val in _LAWS:
        if phrase in ql:
            filters.append(QueryFilter(field="governing_law", op="contains",
                                       value=val, priority=_PRIORITY["governing_law"]))
            found["governing_law"] = val
            break

    # jurisdiction of incorporation (GLEIF entity family); gated by an
    # incorporation/domicile cue so it never clobbers a trading/law query.
    if _JURIS_CUE_RE.search(ql):
        for phrase, code in _JURISDICTIONS:
            if phrase in ql:
                filters.append(QueryFilter(field="jurisdiction", op="=", value=code,
                                           priority=_PRIORITY["jurisdiction"]))
                found["jurisdiction"] = code
                break

    # CUAD clause category (legal_clause family); exact category-name match.
    for cat in _CLAUSE_CATEGORIES:
        if cat.lower() in ql:
            filters.append(QueryFilter(field="clause_category", op="=", value=cat,
                                       priority=_PRIORITY["clause_category"]))
            found["clause_category"] = cat
            break

    # explicit identifiers
    isin = re.search(r"\b([A-Z]{2}[A-Z0-9]{9}\d)\b", q)
    if isin:
        filters.append(QueryFilter(field="isin", op="=", value=isin.group(1),
                                   priority=_PRIORITY["isin"]))
    return filters, found


# --------------------------------------------------------------------------- #
# Ollama structured pass
# --------------------------------------------------------------------------- #
_SYS_PROMPT = (
    "You convert a financial-data search query into JSON filters over a trading "
    "corpus (trades, swap/bond term sheets, positions, counterparties). "
    "Canonical filter fields: currency (one of USD,EUR,GBP,JPY,CHF,CAD,AUD), "
    "instrument (IRS,BASIS_SWAP,CDS,FX_SPOT,FX_FWD,BOND,EQUITY,OPTION,FIXED_BOND,FRN), "
    "notional (number), maturity_year (e.g. 2027), status "
    "(NEW,CONFIRMED,SETTLED,AMENDED,CANCELLED), book (RATES,CREDIT,FX,EQ,GOVT,COMMOD), "
    "governing_law, counterparty_name, isin, cusip. "
    "op must be one of =,!=,>,<,>=,<=,contains. Only emit filters you are confident "
    "about. Put the rest of the meaning into semantic_string. Respond with JSON only."
)


def _ollama_pass(q: str, timeout: float = 20.0) -> Optional[_LLMParse]:
    try:
        import ollama
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "system", "content": _SYS_PROMPT},
                      {"role": "user", "content": q}],
            format=_LLMParse.model_json_schema(),
            options={"temperature": 0},
        )
        content = resp["message"]["content"]
        return _LLMParse.model_validate_json(content)
    except Exception as e:
        print(f"[parser] Ollama unavailable, regex-only ({type(e).__name__}: {e})")
        return None


_VALID_FIELDS = {"currency", "instrument", "notional", "maturity_year",
                 "maturity_date", "status", "book", "governing_law",
                 "counterparty_name", "isin", "cusip", "instrument_id"}


def _normalize_llm_filter(f: _LLMFilter) -> Optional[QueryFilter]:
    """Normalize a single LLM-emitted filter.

    The LLM fallback is ONLY allowed to contribute *soft categoricals*; any filter
    it emits on a precision-critical field (currency / instrument / notional /
    maturity_year / float_index / identifiers) is dropped, because the regex pass
    owns those. Accepted categoricals are pinned to ``priority 0`` so the soft-
    relaxation step removes them FIRST — this is what stops the 3B model's
    ``book=RATES`` guess from silently excluding rows that have a null ``book``.
    """
    field = f.field.strip().lower()
    aliases = {"ccy": "currency", "instrument_type": "instrument",
               "product": "instrument", "amount": "notional", "nominal": "notional",
               "year": "maturity_year", "maturity": "maturity_year",
               "counterparty": "counterparty_name", "law": "governing_law",
               "rating": "internal_rating", "isda": "isda_version"}
    field = aliases.get(field, field)
    if field not in _LLM_ALLOWED_FIELDS:
        return None          # drop precision fields + anything off-vocabulary
    op = f.op.strip()
    if op not in {"=", "!=", ">", "<", ">=", "<=", "contains"}:
        op = "="
    val = str(f.value).strip()
    if not val:
        return None
    return QueryFilter(field=field, op=op, value=val, priority=0)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def parse_query(q: str, use_llm: bool = True) -> ParsedQuery:
    """Parse a free-text query into structured filters + semantic string.

    Regex-first: the deterministic pass runs always and owns the precision-critical
    filters. The Ollama LLM fallback is invoked ONLY when ``use_llm`` is set AND the
    regex pass found no filter at all (a thin / purely-semantic query). When it
    does run, it may only add low-priority soft categoricals + a cleaned semantic
    string. Most real queries carry a currency / instrument / threshold / index and
    therefore skip the LLM entirely (sub-millisecond parse, no over-constraint).
    """
    rx_filters, found = _regex_pass(q)
    by_field: dict[str, QueryFilter] = {f.field: f for f in rx_filters}

    semantic = q
    used_llm = False
    # Regex-first gate: only fall back to the LLM when regex extracted nothing.
    if use_llm and not found:
        llm = _ollama_pass(q)
        used_llm = True
        if llm is not None:
            if llm.semantic_string and llm.semantic_string.strip():
                semantic = llm.semantic_string.strip()
            for lf in llm.filters:
                nf = _normalize_llm_filter(lf)
                if nf is None:
                    continue
                # never override a (precision) field the regex already owns
                by_field.setdefault(nf.field, nf)

    filters = sorted(by_field.values(), key=lambda f: -f.priority)
    return ParsedQuery(filters=filters, semantic_string=semantic, raw_query=q,
                       used_llm=used_llm)
