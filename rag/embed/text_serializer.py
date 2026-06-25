"""Row -> templated 'Field: value | ...' string, and bge-m3 dense embedding.

Serialization principles (matches the KB entry):
  * compact, self-describing ``key: value`` per row (not raw cells);
  * lead with the table family + sheet so cross-table context is embedded;
  * keep amounts together with their currency ("notional: 55,000,000 USD") and
    dates in ISO so BM25 can match "USD", "2027", instrument names, etc.;
  * append free text (comments / desk commentary / clause text) verbatim.
The authoritative numbers/dates/categoricals also live in typed scalar columns
(for ``.where()``); this string carries semantics for the dense + BM25 channels.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

EMB_MODEL_NAME = "BAAI/bge-m3"
EMB_DIM = 1024

# Display order + human label for the common canonical fields.
_FIELD_ORDER = [
    ("instrument", "instrument"), ("product", "product"),
    ("instrument_type", "instrument type"), ("direction", "direction"),
    ("book", "book"), ("status", "status"), ("tenor", "tenor"),
    ("counterparty_name", "counterparty"), ("counterparty_lei", "counterparty LEI"),
    ("lei", "LEI"), ("governing_law", "governing law"), ("isda_version", "ISDA"),
    ("asset_class", "asset class"), ("sector", "sector"),
    ("internal_rating", "rating"), ("country", "country"),
    ("float_index", "float index"), ("price_or_rate", "price/rate"),
    ("fixed_rate", "fixed rate"), ("coupon", "coupon"), ("spread_bps", "spread bps"),
    ("market_value", "market value"), ("dv01", "DV01"),
    ("trade_date", "trade date"), ("effective_date", "effective date"),
    ("as_of_date", "as of"), ("agreement_date", "agreement date"),
    ("isin", "ISIN"), ("cusip", "CUSIP"), ("ticker", "ticker"),
    ("instrument_id", "instrument id"),
    # EDGAR
    ("company_name", "company"), ("form", "form"), ("fy", "fiscal year"),
    ("fp", "fiscal period"), ("tag", "tag"), ("uom", "unit"),
    ("value_num", "value"),
    # real-data families (2026-06-25): fund-fee, entity register, legal, glossary
    ("fund_name", "fund"), ("share_class", "share class"),
    ("expense_ratio", "expense ratio"), ("management_fee", "management fee"),
    ("distribution_12b1_fee", "12b-1 fee"), ("other_expenses", "other expenses"),
    ("net_expense_ratio", "net expense ratio"), ("fee_waiver", "fee waiver"),
    ("expense_example_1yr", "1yr expense example"),
    ("max_sales_charge", "max sales charge"),
    ("legal_name", "legal name"), ("jurisdiction", "jurisdiction"),
    ("legal_form", "legal form"), ("entity_status", "entity status"),
    ("registration_status", "registration status"),
    ("headquarters_country", "HQ country"), ("parent_lei", "parent LEI"),
    ("registration_date", "registration date"),
    ("contract_title", "contract"), ("clause_category", "clause category"),
    ("agreement_id", "agreement"), ("deal_point", "deal point"), ("answer", "answer"),
    ("term", "term"), ("source", "source"), ("register", "register"),
]
_FREE_TEXT = ["comments", "desk_commentary", "clause_text", "definition"]
_DATE_FIELDS = {"trade_date", "effective_date", "as_of_date", "agreement_date"}


def _fmt_amount(v) -> str:
    try:
        return f"{float(v):,.0f}"
    except (TypeError, ValueError):
        return str(v)


def serialize_record(record: dict) -> str:
    """Turn one normalized record into the embedding/BM25 string."""
    f = record["fields"]
    parts: list[str] = [f"{record['table_family']} {record['sheet']}."]

    cur = f.get("currency")
    # amount + currency travel together
    if "notional" in f:
        amt = _fmt_amount(f["notional"])
        parts.append(f"notional: {amt} {cur}".strip() if cur else f"notional: {amt}")
    elif cur:
        parts.append(f"currency: {cur}")

    if "maturity_date" in f:
        parts.append(f"maturing {f['maturity_date']}")

    seen = {"notional", "currency", "maturity_date", "maturity_year"}
    for key, label in _FIELD_ORDER:
        if key in seen or key not in f:
            continue
        seen.add(key)
        val = f[key]
        if key in ("value_num", "market_value", "dv01", "spread_bps"):
            val = _fmt_amount(val)
        parts.append(f"{label}: {val}")

    # any remaining canonical fields not in the explicit order
    for key, val in f.items():
        if key in seen or key in _FREE_TEXT or key.startswith("x_"):
            continue
        seen.add(key)
        parts.append(f"{key.replace('_', ' ')}: {val}")

    for key in _FREE_TEXT:
        if f.get(key):
            parts.append(str(f[key]))

    return " | ".join(parts)


# --------------------------------------------------------------------------- #
# bge-m3 dense embedding (GPU, batched). Free the model when done.
# --------------------------------------------------------------------------- #
_EMBEDDER = None


def load_embedder(device: str = "cuda"):
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        import torch
        dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        _EMBEDDER = SentenceTransformer(EMB_MODEL_NAME, device=dev)
    return _EMBEDDER


def embed_texts(texts: Iterable[str], batch_size: int = 64,
                device: str = "cuda", show_progress: bool = False,
                model=None) -> np.ndarray:
    """Embed serialized rows with bge-m3 -> (N, 1024) float32, L2-normalized.

    ``batch_size`` is kept modest (64) to be a polite GPU citizen while another
    sprint may be training concurrently on the same 4090.
    """
    model = model or load_embedder(device=device)
    texts = list(texts)
    if not texts:
        return np.zeros((0, EMB_DIM), dtype=np.float32)
    vecs = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=show_progress,
    )
    return vecs.astype(np.float32)


def embed_query(text: str, device: str = "cuda", model=None) -> np.ndarray:
    return embed_texts([text], device=device, model=model)[0]


def free_embedder():
    """Release the embedder + free GPU memory (be polite to concurrent jobs)."""
    global _EMBEDDER
    if _EMBEDDER is not None:
        del _EMBEDDER
        _EMBEDDER = None
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
