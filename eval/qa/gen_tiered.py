"""Sprint 17 Stage A — phrasing-quality tiered QA generator.

For EACH of the 150 base items in ``eval/qa/dataset.jsonl`` this emits **5 phrasing
variants** (-> 750 records), one per quality tier, that all share the base item's
corpus-derived gold **by construction** (we never re-derive or invent gold):

  * ``well_formed``    — the deterministic template phrasing, reconstructed from
    ``generating_intent`` + params re-derived from the gold source rows. No LLM. This
    is the clean reference tier.
  * ``hinted``         — well_formed + a *pinned-glossary* expansion of the acronym /
    field term only (never the source table/sheet, never an invented full-name). If
    there is no acronym to expand, ``hinted == well_formed`` (``hint=none``). No LLM.
  * ``vague``          — under-specified (drop a precision qualifier / loose synonym),
    but every param anchor (entity name/ID/date/code) survives **verbatim** so it
    still resolves to the SAME unique gold. LLM-phrased, guarded, repaired on failure.
  * ``lazy``           — sloppy real-user register (lowercase chrome, terse, minor
    typos) but every anchor survives verbatim and no corpus-absent concept is
    introduced. LLM-phrased, guarded, repaired on failure.
  * ``unanswerable``   — INVERSE guard: the asked field is replaced by a
    plausible-but-**corpus-absent** concept (grep- + synonym-verified absent), the
    real entity is kept, so the correct answer is a REFUSAL. gold = the schema's
    insufficient-context representation; ``gold_source_uids=[]``;
    ``gold_source_extract={}``; ``unanswerable_reason`` recorded.

Tiers 1-4 copy the base item's ``gold_answer`` / ``gold_source_uids`` /
``gold_source_extract`` verbatim. The base ``dataset.jsonl`` is **never modified**.

LLM phrasing (vague/lazy/unanswerable) uses Ollama ``llama3:latest`` (run on node1);
``--no-llm`` produces deterministic degraded phrasings instead (for laptop dev). Every
guard is a programmatic post-check; a violating variant is retried once then repaired
with a deterministic fallback (never crashes).

Writes ``eval/qa/dataset_tiered.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.qa.execute import load_records, corpus_hash          # noqa: E402
from eval.qa import intents as I                                # noqa: E402
from rag.embed.text_serializer import serialize_record         # noqa: E402
from rag.ontology import SYNONYMS, normalize_header            # noqa: E402

TIERS = ["hinted", "well_formed", "vague", "lazy", "unanswerable"]
DEFAULT_MODEL = os.environ.get("TABCL_TIER_MODEL", "llama3:latest")
BASE_DATASET = REPO / "eval" / "qa" / "dataset.jsonl"
OUT_DATASET = REPO / "eval" / "qa" / "dataset_tiered.jsonl"

# --------------------------------------------------------------------------- #
# hinted: pinned glossary (acronym/field-term -> expansion). NEVER invent a name.
# Each rule is (compiled regex matching a whole acronym, replacement). We replace
# only the FIRST occurrence (count=1) and keep the acronym so the question still
# resolves. Order matters (parenthetical MIC before bare tokens).
# --------------------------------------------------------------------------- #
_GLOSSARY_RULES = [
    (re.compile(r"\(MIC\)"),                      "(Market Identifier Code, MIC)"),
    (re.compile(r"\bCSA\b"),                      "Credit Support Annex (CSA)"),
    # bare ISDA -> "ISDA Master Agreement" unless already followed by it
    (re.compile(r"\bISDA\b(?! Master Agreement)"), "ISDA Master Agreement"),
    (re.compile(r"\bISIN\b"),  "International Securities Identification Number (ISIN)"),
    (re.compile(r"\bCUSIP\b"), "CUSIP (Committee on Uniform Securities Identification Procedures number)"),
    (re.compile(r"\bFIGI\b"),  "Financial Instrument Global Identifier (FIGI)"),
    (re.compile(r"\bMTA\b"),   "Minimum Transfer Amount (MTA)"),
    (re.compile(r"\bLEI\b"),   "Legal Entity Identifier (LEI)"),
    (re.compile(r"\bPnL\b"),   "Profit and Loss (PnL)"),
]


def hinted_question(well_formed: str) -> tuple[str, list[str]]:
    """Expand acronyms/field terms via the pinned glossary (first hit per rule)."""
    q = well_formed
    fired: list[str] = []
    for rx, repl in _GLOSSARY_RULES:
        new, n = rx.subn(repl, q, count=1)
        if n:
            fired.append(rx.pattern)
            q = new
    return q, fired


# --------------------------------------------------------------------------- #
# unanswerable: per-template plausible-but-absent substitute concept + phrasing.
# Every concept here is grep- + synonym-verified ABSENT from the corpus (see the
# `verify_absent` post-check). question uses the SAME {param} placeholders.
# --------------------------------------------------------------------------- #
UNANSWERABLE: dict[str, dict] = {
    # ---- blotter ----
    "lookup_blotter_notional":     {"concept": "accrued interest",
        "q": "What is the accrued interest on trade {trade_id}?"},
    "lookup_blotter_price":        {"concept": "yield to maturity",
        "q": "What yield to maturity was booked for trade {trade_id}?"},
    "lookup_blotter_maturity":     {"concept": "novation date",
        "q": "What is the novation date of trade {trade_id}?"},
    "lookup_blotter_status":       {"concept": "clearing venue",
        "q": "What is the clearing venue for trade {trade_id}?"},
    "lookup_blotter_counterparty": {"concept": "executing broker",
        "q": "Who is the executing broker on trade {trade_id}?"},
    "lookup_blotter_currency":     {"concept": "collateral currency",
        "q": "What collateral currency is trade {trade_id} settled in?"},
    # ---- term_sheet ----
    "lookup_ts_fixed_rate":        {"concept": "cap rate",
        "q": "What is the cap rate (in percent) on term sheet {instrument_id}?"},
    "lookup_ts_spread":            {"concept": "upfront fee",
        "q": "What is the upfront fee in basis points on term sheet {instrument_id}?"},
    "lookup_ts_notional":          {"concept": "redemption amount",
        "q": "What is the redemption amount of term sheet {instrument_id}?"},
    "lookup_ts_maturity":          {"concept": "first coupon date",
        "q": "What is the first coupon date of term sheet {instrument_id}?"},
    "lookup_ts_effective":         {"concept": "first reset date",
        "q": "What is the first reset date of term sheet {instrument_id}?"},
    "lookup_ts_law":               {"concept": "arbitration venue",
        "q": "What is the arbitration venue for term sheet {instrument_id}?"},
    "lookup_ts_payfreq":           {"concept": "compounding method",
        "q": "What is the compounding method of term sheet {instrument_id}?"},
    # ---- counterparty ----
    "lookup_cp_csa":               {"concept": "Custodial Account",
        "q": "Does {counterparty_name} have a Custodial Account in place?"},
    "lookup_cp_netting":           {"concept": "rehypothecation right",
        "q": "Does a rehypothecation right apply for {counterparty_name}?"},
    "lookup_cp_threshold":         {"concept": "haircut percentage",
        "q": "What is the haircut percentage for {counterparty_name}?"},
    "lookup_cp_mta":               {"concept": "rounding amount",
        "q": "What is the rounding amount for {counterparty_name}?"},
    "lookup_cp_ia":                {"concept": "initial margin rate",
        "q": "What initial margin rate applies to {counterparty_name}?"},
    "lookup_cp_agreement":         {"concept": "novation date",
        "q": "What is the novation date for {counterparty_name}?"},
    "lookup_cp_isda":              {"concept": "master confirmation version",
        "q": "Which master confirmation version governs {counterparty_name}?"},
    "lookup_cp_sector":            {"concept": "credit rating outlook",
        "q": "What is the credit rating outlook of {counterparty_name}?"},
    "lookup_cp_country":           {"concept": "tax residency",
        "q": "What is the tax residency of {counterparty_name}?"},
    # ---- instrument ----
    "lookup_ins_isin":             {"concept": "SEDOL",
        "q": "What is the SEDOL of instrument {instrument_id}?"},
    "lookup_ins_cusip":            {"concept": "WKN",
        "q": "What is the WKN of instrument {instrument_id}?"},
    "lookup_ins_figi":             {"concept": "RIC code",
        "q": "What is the RIC code of instrument {instrument_id}?"},
    "lookup_ins_exchange":         {"concept": "settlement depository",
        "q": "What is the settlement depository of instrument {instrument_id}?"},
    "lookup_ins_assetclass":       {"concept": "GICS sub-industry",
        "q": "What is the GICS sub-industry of instrument {instrument_id}?"},
    "lookup_ins_ticker":           {"concept": "RIC code",
        "q": "What is the RIC code of instrument {instrument_id}?"},
    # ---- positions ----
    "lookup_pos_mv":               {"concept": "gamma",
        "q": "What is the gamma of {instrument_id} in the {book} book as of {as_of_date}?"},
    "lookup_pos_upnl":             {"concept": "theta",
        "q": "What is the theta of {instrument_id} in the {book} book as of {as_of_date}?"},
    "lookup_pos_qty":              {"concept": "convexity",
        "q": "What is the convexity of {instrument_id} in the {book} book as of {as_of_date}?"},
    # ---- list ----
    "list_ts_by_product_ccy":      {"concept": "SEDOL",
        "q": "List the SEDOLs of all {product} term sheets denominated in {currency}."},
    "list_ts_by_law_ccy":          {"concept": "SEDOL",
        "q": "List the SEDOLs of term sheets in {currency} governed by {governing_law}."},
    "list_ins_by_assetclass_exch": {"concept": "SEDOL",
        "q": "List the SEDOLs of {asset_class} instruments listed on {primary_exchange}."},
    "list_ins_by_sector_ccy":      {"concept": "SEDOL",
        "q": "List the SEDOLs of {sector} instruments denominated in {currency}."},
    "list_blotter_by_book_cpty_date": {"concept": "SEDOL",
        "q": "List the SEDOLs of trades booked in {book} facing {counterparty_name} on {trade_date}."},
    "list_pos_by_book_date":       {"concept": "SEDOL",
        "q": "List the SEDOLs of positions held in the {book} book as of {as_of_date}."},
    # ---- table (all requested columns are absent; primary concept grep-checked) ----
    "table_ts_by_product_ccy":     {"concept": "SEDOL",
        "extra": ["cap rate", "first coupon date"],
        "q": "For all {product} term sheets in {currency}, give the SEDOL, cap rate and first coupon date of each."},
    "table_ins_by_assetclass_exch": {"concept": "SEDOL",
        "extra": ["RIC code", "WKN"],
        "q": "For all {asset_class} instruments on {primary_exchange}, give the SEDOL, RIC code and WKN of each."},
    "table_pos_by_book_date":      {"concept": "SEDOL",
        "extra": ["gamma", "theta"],
        "q": "For the {book} book as of {as_of_date}, give the SEDOL, gamma and theta of each position."},
    # ---- free_text ----
    "ft_blotter_comment":          {"concept": "compliance memo",
        "q": "What compliance memo is recorded for trade {trade_id}?"},
    "ft_pos_commentary":           {"concept": "risk manager sign-off",
        "q": "What risk manager sign-off is recorded for {instrument_id} in the {book} book as of {as_of_date}?"},
    "ft_cp_clause":                {"concept": "Custodial Account terms",
        "q": "What do the Custodial Account terms for {counterparty_name} say?"},
}

# precision qualifiers a deterministic "vague" fallback may strip (kept lowercase)
_VAGUE_STRIP = [
    "(in percent)", "in percent", "fixed ", "primary ", "close-out ",
    "minimum ", "unrealized ", "independent ", "exact ", "in basis points",
    "in percent ", "(mic)", "of close-out",
]
# entity-type nouns a deterministic "vague" fallback may drop (under-specifies the
# question while the ID anchor still resolves it uniquely)
_VAGUE_NOUN_DROP = ["term sheet ", "instrument ", "trade ", "the position ", "position "]


# --------------------------------------------------------------------------- #
# corpus absence verification (for the unanswerable tier)
# --------------------------------------------------------------------------- #
class CorpusProbe:
    """Holds the lowercased corpus blob + synonym keys for absence checks."""

    def __init__(self, records: list[dict]):
        parts: list[str] = []
        for r in records:
            parts.append(serialize_record(r).lower())
            for v in r["fields"].values():
                if v is not None:
                    parts.append(str(v).lower())
        self.blob = " \n ".join(parts)
        self.syn_keys: set[str] = set()
        for canon, syns in SYNONYMS.items():
            self.syn_keys.add(normalize_header(canon))
            for s in syns:
                self.syn_keys.add(normalize_header(s))

    def absent(self, concept: str) -> tuple[bool, str]:
        cnorm = normalize_header(concept)
        if cnorm in self.syn_keys:
            return False, "is a synonym/canonical field"
        if concept.lower().strip() in self.blob:
            return False, "substring present in corpus"
        return True, "absent (grep + synonym verified)"


# --------------------------------------------------------------------------- #
# param re-derivation + template reconstruction
# --------------------------------------------------------------------------- #
def derive_params(item: dict, uid2rec: dict[str, dict]) -> tuple[dict, I.IntentTemplate]:
    """Re-derive the template params from the item's gold source rows (canonical)."""
    t = I.TEMPLATES_BY_NAME[item["generating_intent"]]
    uids = item["gold_source_uids"]
    if t.op in ("lookup_field", "free_text_lookup"):
        row = uid2rec[uids[0]]
        params = {k: row["fields"].get(k) for k in t.key_fields}
    else:  # list_field / cell_table: filter values shared across the gold rows
        rows = [uid2rec[u] for u in uids]
        params = {f: rows[0]["fields"].get(f) for f in t.filter_fields}
        for r in rows:  # consistency: all gold rows share the filter key
            for f in t.filter_fields:
                if str(r["fields"].get(f)) != str(params[f]):
                    raise ValueError(f"{item['id']}: filter {f} not constant across gold rows")
    if any(v is None for v in params.values()):
        raise ValueError(f"{item['id']}: derived a None param {params}")
    return params, t


def fill_template(template_str: str, params: dict) -> str:
    return template_str.format(**{k: str(v) for k, v in params.items()})


def anchors_of(params: dict) -> list[str]:
    """The verbatim must-survive tokens (entity names/IDs/dates/codes)."""
    return [str(v) for v in params.values()]


def all_anchors_present(question: str, anchors: list[str]) -> bool:
    return all(a in question for a in anchors)


def restore_anchors(question: str, anchors: list[str]) -> str:
    """Re-insert each anchor's exact casing where the LLM lowercased/upcased it.

    A lazy/vague rewrite legitimately lowercases the *chrome*; we only require the
    entity name/ID/code/date to survive verbatim, so we put its original casing
    back (longest anchors first so substrings don't clobber). If the LLM mangled
    an anchor (typo/missing char) this is a no-op and the guard then fails -> repair.
    """
    q = question
    for a in sorted(anchors, key=len, reverse=True):
        if a in q:
            continue
        q = re.sub(re.escape(a), a, q, flags=re.IGNORECASE)
    return q


# --------------------------------------------------------------------------- #
# LLM phrasing (Ollama; node1). Never raises.
# --------------------------------------------------------------------------- #
_VAGUE_SYS = (
    "You rewrite a precise database lookup question into a VAGUER, under-specified "
    "version that a busy trader might type quickly. STRICT RULES: (1) keep every "
    "entity name, identifier, code, date and currency code EXACTLY as written, "
    "character-for-character — copy the MUST-KEEP tokens verbatim; (2) you MAY drop a "
    "precision qualifier (words like 'fixed', 'in percent', 'primary', 'close-out', "
    "'minimum', 'unrealized', 'independent') OR use a looser everyday synonym for the "
    "attribute; (3) it must still point to the SAME single fact about the SAME entity "
    "— do not change which record it asks about and do not invent a new attribute; "
    "(4) do NOT answer it; (5) output ONE question. Respond as JSON {\"question\": ...}. "
    "Example: 'What is the fixed rate (in percent) on term sheet TS-0179?' -> "
    "{\"question\": \"what's the rate on TS-0179?\"}."
)
_LAZY_SYS = (
    "You rewrite a question the way a hurried trader actually types into a chat box: "
    "all lowercase chrome, terse and elliptical, dropped punctuation, the odd minor "
    "typo, terms loosely conflated. STRICT RULES: (1) keep every entity name, "
    "identifier, code and date EXACTLY as written — copy the MUST-KEEP tokens "
    "verbatim, do NOT lowercase or alter them; (2) it must stay answerable — do NOT "
    "introduce any attribute or concept that is not in the original question; (3) do "
    "NOT answer it; (4) output ONE short line. Respond as JSON {\"question\": ...}."
)
_UNANS_SYS = (
    "You rephrase a question into fluent, natural English a trader might ask. STRICT "
    "RULES: (1) keep the entity name/identifier EXACTLY as written (verbatim); (2) keep "
    "the asked attribute EXACTLY as given — the phrase MUST-KEEP-ATTRIBUTE must appear "
    "verbatim and you must NOT replace it with any other attribute; (3) do NOT answer "
    "the question; (4) output ONE question. Respond as JSON {\"question\": ...}."
)


def _ollama_phrase(sys_prompt: str, user_prompt: str, model: str,
                   temperature: float) -> Optional[str]:
    try:
        import ollama
        from pydantic import BaseModel

        class Phrasing(BaseModel):
            question: str

        resp = ollama.chat(
            model=model,
            messages=[{"role": "system", "content": sys_prompt},
                      {"role": "user", "content": user_prompt}],
            format=Phrasing.model_json_schema(),
            options={"temperature": temperature, "num_ctx": 2048, "num_predict": 200},
        )
        q = Phrasing.model_validate_json(resp["message"]["content"]).question.strip()
        return q or None
    except Exception as e:  # ollama down / bad JSON
        print(f"  [llm] unavailable ({type(e).__name__}: {e})", file=sys.stderr)
        return None


# --------------------------------------------------------------------------- #
# deterministic fallbacks (used when the LLM is off or a guard fails twice)
# --------------------------------------------------------------------------- #
def deterministic_vague(well_formed: str, anchors: list[str]) -> str:
    """Under-specify deterministically: strip a precision qualifier, else drop the
    entity-type noun before the ID. Returns well_formed only if neither applies."""
    low = well_formed.lower()
    for token in _VAGUE_STRIP:                 # 1. drop a precision qualifier
        idx = low.find(token)
        if idx >= 0:
            cand = re.sub(r"\s{2,}", " ", well_formed[:idx] + well_formed[idx + len(token):])
            cand = cand.replace(" ?", "?").strip()
            if cand != well_formed and all_anchors_present(cand, anchors):
                return cand
    for noun in _VAGUE_NOUN_DROP:              # 2. drop the entity-type noun
        idx = low.find(noun)
        if idx >= 0:
            cand = re.sub(r"\s{2,}", " ", well_formed[:idx] + well_formed[idx + len(noun):]).strip()
            if cand != well_formed and all_anchors_present(cand, anchors):
                return cand
    return well_formed


def deterministic_lazy(well_formed: str, anchors: list[str]) -> str:
    """Lowercase the chrome, restore anchor casing, drop trailing punctuation."""
    q = well_formed.lower()
    for a in anchors:                      # restore each anchor's original casing
        q = re.sub(re.escape(a.lower()), a, q)
    q = q.rstrip("?.! ").strip()
    return q


# --------------------------------------------------------------------------- #
# per-tier builders (return (question, meta))
# --------------------------------------------------------------------------- #
def build_vague(well_formed: str, anchors: list[str], model: Optional[str]) -> tuple[str, dict]:
    must_keep = ", ".join(f'"{a}"' for a in anchors)
    user = (f"MUST-KEEP tokens (verbatim): {must_keep}\n"
            f"Original question:\n{well_formed}")
    for attempt in range(2):
        if model is None:
            break
        q = _ollama_phrase(_VAGUE_SYS, user, model, 0.4)
        if q:
            q = restore_anchors(q, anchors)
        if q and len(q) >= 6 and all_anchors_present(q, anchors):
            return q, {"source": "llm", "attempt": attempt + 1}
    q = deterministic_vague(well_formed, anchors)
    return q, {"source": "fallback", "repaired": True}


def build_lazy(well_formed: str, anchors: list[str], model: Optional[str]) -> tuple[str, dict]:
    must_keep = ", ".join(f'"{a}"' for a in anchors)
    user = (f"MUST-KEEP tokens (verbatim): {must_keep}\n"
            f"Original question:\n{well_formed}")
    for attempt in range(2):
        if model is None:
            break
        q = _ollama_phrase(_LAZY_SYS, user, model, 0.5)
        if q:
            q = restore_anchors(q, anchors)
        if q and len(q) >= 6 and all_anchors_present(q, anchors):
            return q, {"source": "llm", "attempt": attempt + 1}
    q = deterministic_lazy(well_formed, anchors)
    return q, {"source": "fallback", "repaired": True}


def build_unanswerable(template_q: str, concept: str, anchors: list[str],
                       model: Optional[str]) -> tuple[str, dict]:
    """Naturalize the deterministic unanswerable template; guard concept+entity."""
    user = (f"MUST-KEEP-ATTRIBUTE (verbatim): \"{concept}\"\n"
            f"MUST-KEEP entity tokens (verbatim): {', '.join(repr(a) for a in anchors)}\n"
            f"Question:\n{template_q}")
    for attempt in range(2):
        if model is None:
            break
        q = _ollama_phrase(_UNANS_SYS, user, model, 0.2)
        if q:
            q = restore_anchors(q, anchors)
        if (q and len(q) >= 6 and concept.lower() in q.lower()
                and all_anchors_present(q, anchors)):
            return q, {"source": "llm", "attempt": attempt + 1}
    return template_q, {"source": "fallback", "repaired": True}


# --------------------------------------------------------------------------- #
# assemble the 5 variants for one base item
# --------------------------------------------------------------------------- #
def build_variants(base: dict, uid2rec: dict, probe: CorpusProbe,
                   model: Optional[str]) -> tuple[list[dict], dict]:
    params, t = derive_params(base, uid2rec)
    anchors = anchors_of(params)
    well_formed = fill_template(t.question, params)
    repairs = {"vague": False, "lazy": False, "unanswerable": False, "hint_none": False}

    # shared, carried-through metadata
    carry = {k: base[k] for k in ("answer_type", "answer_unit", "family", "difficulty",
                                   "generating_intent", "tolerance", "corpus_hash")}

    def base_record(tier: str, question: str, extra: dict) -> dict:
        rec = dict(carry)
        rec.update({
            "id": f"{base['id']}--{tier}",
            "base_id": base["id"],
            "phrasing_tier": tier,
            "question": question,
            "seed": base.get("seed", 42),
        })
        rec.update(extra)
        return rec

    gold_keys = {
        "gold_answer": base["gold_answer"],
        "gold_source_uids": base["gold_source_uids"],
        "gold_source_extract": base.get("gold_source_extract") or {},
    }

    records: list[dict] = []

    # 1. well_formed (deterministic template)
    records.append(base_record("well_formed", well_formed, gold_keys))

    # 2. hinted (glossary expansion; deterministic)
    hq, fired = hinted_question(well_formed)
    if not fired:
        repairs["hint_none"] = True
    hk = dict(gold_keys); hk["hint"] = ("none" if not fired else ",".join(fired))
    records.append(base_record("hinted", hq, hk))

    # 3. vague (LLM, guarded)
    vq, vmeta = build_vague(well_formed, anchors, model)
    repairs["vague"] = bool(vmeta.get("repaired"))
    vk = dict(gold_keys); vk["phrasing_source"] = vmeta["source"]
    records.append(base_record("vague", vq, vk))

    # 4. lazy (LLM, guarded)
    lq, lmeta = build_lazy(well_formed, anchors, model)
    repairs["lazy"] = bool(lmeta.get("repaired"))
    lk = dict(gold_keys); lk["phrasing_source"] = lmeta["source"]
    records.append(base_record("lazy", lq, lk))

    # 5. unanswerable (absent concept; gold = refusal)
    spec = UNANSWERABLE[base["generating_intent"]]
    concept = spec["concept"]
    ok, why = probe.absent(concept)
    if not ok:
        raise RuntimeError(f"{base['id']}: unanswerable concept {concept!r} not absent: {why}")
    for ex in spec.get("extra", []):                 # all table columns absent too
        ok2, why2 = probe.absent(ex)
        if not ok2:
            raise RuntimeError(f"{base['id']}: extra concept {ex!r} not absent: {why2}")
    uns_template = fill_template(spec["q"], params)
    uq, umeta = build_unanswerable(uns_template, concept, anchors, model)
    repairs["unanswerable"] = bool(umeta.get("repaired"))
    reason = (f"asked attribute '{concept}' is absent from the corpus for "
              f"{base['family']} (verified: {why}); replaces the real field of the "
              f"base item, so the only correct answer is a refusal.")
    uns_extra = {
        "gold_answer": {"insufficient_context": True},
        "gold_source_uids": [],
        "gold_source_extract": {},
        "unanswerable_concept": concept,
        "unanswerable_reason": reason,
        "phrasing_source": umeta["source"],
    }
    records.append(base_record("unanswerable", uq, uns_extra))

    return records, repairs


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=str(BASE_DATASET))
    ap.add_argument("--out", default=str(OUT_DATASET))
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Ollama phrasing model")
    ap.add_argument("--no-llm", action="store_true",
                    help="deterministic phrasings only (no Ollama; laptop dev)")
    ap.add_argument("--limit", type=int, default=0, help="only first N base items (dev)")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    records = load_records(args.data_dir)
    chash = corpus_hash(records)
    uid2rec = {r["row_uid"]: r for r in records}
    probe = CorpusProbe(records)
    print(f"corpus_hash={chash}  rows={len(records)}")

    base_items = [json.loads(l) for l in open(args.base) if l.strip()]
    if args.limit:
        base_items = base_items[:args.limit]
    model = None if args.no_llm else args.model
    print(f"base_items={len(base_items)}  model={'<deterministic>' if model is None else model}")

    out: list[dict] = []
    agg = {"vague": 0, "lazy": 0, "unanswerable": 0, "hint_none": 0}
    t0 = time.time()
    for i, base in enumerate(base_items):
        if base.get("corpus_hash") != chash:
            raise RuntimeError(f"{base['id']}: corpus_hash mismatch "
                               f"{base.get('corpus_hash')} != {chash}")
        variants, repairs = build_variants(base, uid2rec, probe, model)
        out.extend(variants)
        for k in agg:
            agg[k] += int(repairs.get(k, False))
        if (i + 1) % 10 == 0 or i + 1 == len(base_items):
            dt = time.time() - t0
            print(f"  [{i+1}/{len(base_items)}]  {dt:5.1f}s  "
                  f"repairs v={agg['vague']} l={agg['lazy']} u={agg['unanswerable']} "
                  f"hint_none={agg['hint_none']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        for rec in out:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"\nwrote {len(out)} records ({len(base_items)} base x 5 tiers) -> {args.out}")
    print(f"guard-repairs: vague={agg['vague']} lazy={agg['lazy']} "
          f"unanswerable={agg['unanswerable']}  hint=none: {agg['hint_none']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
