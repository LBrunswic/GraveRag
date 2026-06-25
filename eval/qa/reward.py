"""Typed, programmatic reward for grading a ``/chat`` response against a ``QAItem``.

Every component is logged (nothing hidden). The scorers are typed by
``answer_type`` and tolerant to the harmless formatting drift constrained decoding
still allows (``55,000,000`` vs ``55000000.0``), but strict on the actual value:

  * ``score_number`` — relative tolerance with a tiny absolute floor (parses string
    answers via ``rag.ingest.spreadsheet_loader.parse_number``).
  * ``score_date``   — ISO ``YYYY-MM-DD`` equality.
  * ``score_bool``   — boolean equality (Y/N/Yes/No/True/False extracted).
  * ``score_list`` / ``score_table`` — set & cell P/R/F1 via the shared
    ``eval.metrics.prf1`` (canonicalized tokens; table is graded value-by-value so a
    reordered column or relabelled header doesn't unfairly zero it).
  * ``score_text``   — normalized token-set P/R/F1 (soft; for free-text notes).
  * ``score_sources`` — P/R/F1 of cited ``row_uid`` vs ``gold_source_uids``.

``combined_reward = 0.6*answer + 0.4*source_F1`` and the orthogonal
``grounded_correct`` (answer correct AND at least one gold source cited).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from rag.ingest.spreadsheet_loader import parse_number
from eval.metrics import prf1
from eval.qa.execute import parse_bool
from eval.qa.schema import QAItem, RewardResult

# reward weighting
W_ANSWER, W_SOURCE = 0.6, 0.4
# per-type bar for "answer_correct" (continuous answer_score still flows into combined)
CORRECT_BAR = {
    "number": 0.999, "date": 0.999, "bool": 0.999,
    "list": 0.999, "table": 0.999, "text": 0.6,
}
_NUMERIC_RE = re.compile(r"^[\$€£¥]?\s*[+-]?[\d,]+(\.\d+)?\s*(%|bps|bp)?$", re.I)
# a number embedded anywhere in free text (e.g. "...is 55,000,000 USD.")
_NUM_IN_TEXT_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_STOP = {"the", "a", "an", "of", "to", "and", "is", "for", "in", "on", "at"}
# yes/no sentiment cues for extracting a bool from a free-text chatbot answer.
# Resolved POSITIONALLY (first cue wins) so "No, a CSA is not in place" is False
# even though it contains the substring "in place" (the prior version matched the
# affirmative regex first and mis-scored every negated CSA/netting answer as True).
_BOOL_NEG_RE = re.compile(
    r"\bno\b|\bnot\b|\bnone\b|\bnever\b|\bfalse\b|\bn/?a\b|\bwithout\b|"
    r"\bdoes not\b|\bis not\b|\bisn't\b|\bno csa\b|\bnot in place\b|\bnot apply\b")
_BOOL_POS_RE = re.compile(
    r"\byes\b|\btrue\b|\bin place\b|\bapplies\b|\bdoes apply\b|\bin effect\b|"
    r"\bpresent\b|\benforceable\b")


# --------------------------------------------------------------------------- #
# canonicalization
# --------------------------------------------------------------------------- #
def _num_key(x: float) -> str:
    r = round(float(x), 4)
    return str(int(r)) if r == int(r) else f"{r:.4f}".rstrip("0")


def _canon_token(v: Any) -> str:
    """Canonical comparison key for a scalar cell / list item.

    Numeric-looking strings collapse to a rounded numeric key (so ``55,000,000`` ==
    ``55000000.0``); everything else collapses to its lowercased alphanumerics (so
    ``TS-0179`` is NOT mis-parsed as the number 179).
    """
    s = str(v).strip()
    if not s:
        return ""
    if _NUMERIC_RE.match(s):
        n = parse_number(s)
        if n is not None:
            return _num_key(n)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _tokset(text: Any) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", str(text or "").lower())
    return {t for t in toks if t not in _STOP}


def _table_cells(table: dict) -> set[str]:
    """Flatten a table to a set of canonical cell-value tokens (column-agnostic).

    Accepts both the gold shape (``rows: [[c, ...]]``) and the ``ChatAnswer`` shape
    (``rows: [{cells: [c, ...]}]``).
    """
    out: set[str] = set()
    if not isinstance(table, dict):
        return out
    for r in table.get("rows", []) or []:
        cells = r.get("cells", []) if isinstance(r, dict) else r
        for c in cells or []:
            tok = _canon_token(c)
            if tok:
                out.add(tok)
    return out


# --------------------------------------------------------------------------- #
# typed scorers
# --------------------------------------------------------------------------- #
def score_number(pred, gold, rel_tol: float = 0.0, abs_tol: float = 1e-6) -> float:
    if pred is None:
        return 0.0
    p = pred if isinstance(pred, (int, float)) else parse_number(pred)
    if p is None:
        return 0.0
    g = float(gold)
    return 1.0 if abs(float(p) - g) <= max(rel_tol * abs(g), abs_tol) else 0.0


def score_date(pred, gold) -> float:
    if not pred:
        return 0.0
    m = _ISO_RE.search(str(pred))
    p = m.group(0) if m else str(pred).strip()
    return 1.0 if p == str(gold).strip() else 0.0


def score_bool(pred, gold) -> float:
    b = parse_bool(pred) if not isinstance(pred, bool) else pred
    if b is None:
        return 0.0
    return 1.0 if bool(b) == bool(gold) else 0.0


def score_list(pred_list, gold_list) -> tuple[float, float, float]:
    p = {_canon_token(x) for x in (pred_list or []) if str(x).strip()}
    g = {_canon_token(x) for x in (gold_list or []) if str(x).strip()}
    return prf1(p, g)


def score_table(pred_table, gold_table) -> tuple[float, float, float]:
    return prf1(_table_cells(pred_table or {}), _table_cells(gold_table or {}))


def score_text(pred, gold) -> tuple[float, float, float]:
    return prf1(_tokset(pred), _tokset(gold))


def score_sources(cited_uids, gold_uids) -> tuple[float, float, float]:
    return prf1(set(cited_uids or []), set(gold_uids or []))


def combined_reward(answer_score: float, source_f1: float) -> float:
    return W_ANSWER * answer_score + W_SOURCE * source_f1


def is_refusal_gold(gold: Any) -> bool:
    """True iff the gold answer is the unanswerable/refusal tier (S17).

    The unanswerable phrasing tier sets ``gold_answer = {"insufficient_context": true}``
    with no gold sources: the only correct response is a REFUSAL. (A ``table`` gold is
    also a dict but carries ``columns``/``rows`` and no truthy ``insufficient_context``,
    so it is never mistaken for a refusal.)
    """
    return isinstance(gold, dict) and bool(gold.get("insufficient_context"))


# --------------------------------------------------------------------------- #
# extract the predicted value from a ChatAnswer (by the QAItem answer_type)
# --------------------------------------------------------------------------- #
def _extract_bool(ans: dict) -> Optional[bool]:
    txt = (ans.get("answer_text") or "").lower()
    if txt.strip():
        mneg = _BOOL_NEG_RE.search(txt)
        mpos = _BOOL_POS_RE.search(txt)
        if mneg and mpos:               # whichever sentiment appears first wins
            return mpos.start() < mneg.start()
        if mneg:
            return False
        if mpos:
            return True
    b = parse_bool(txt.strip())
    if b is not None:
        return b
    if ans.get("value_number") in (0, 1, 0.0, 1.0):
        return bool(ans["value_number"])
    for v in (ans.get("value_list") or []):
        b = parse_bool(v)
        if b is not None:
            return b
    return None


def extract_prediction(answer: dict, answer_type: str):
    """Pull the typed prediction out of a ``ChatAnswer`` dict for ``answer_type``."""
    if answer_type == "number":
        v = answer.get("value_number")
        if v is not None:
            return v
        m = _NUM_IN_TEXT_RE.search(answer.get("answer_text") or "")
        return parse_number(m.group(0)) if m else None
    if answer_type == "date":
        v = answer.get("value_date")
        if v:
            return v
        m = _ISO_RE.search(answer.get("answer_text") or "")
        return m.group(0) if m else None
    if answer_type == "bool":
        return _extract_bool(answer)
    if answer_type == "list":
        v = answer.get("value_list")
        if v:
            return v
        txt = answer.get("answer_text") or ""
        return [s.strip() for s in re.split(r"[,\n;]+", txt) if s.strip()]
    if answer_type == "table":
        return answer.get("value_table") or {}
    return answer.get("answer_text") or ""


# --------------------------------------------------------------------------- #
# score one item
# --------------------------------------------------------------------------- #
def score_item(qa: QAItem | dict, response: dict) -> RewardResult:
    """Grade a ``/chat`` ``response`` dict against a ``QAItem`` -> ``RewardResult``."""
    if isinstance(qa, QAItem):
        qa = qa.__dict__
    atype = qa["answer_type"]
    gold = qa["gold_answer"]
    answer = response.get("answer", {}) or {}
    citations = response.get("citations", []) or []
    cited_uids = [c.get("row_uid") for c in citations if c.get("row_uid")]
    insufficient = bool(answer.get("insufficient_context", False))

    detail: dict[str, Any] = {}

    # ----------------------------------------------------------------------- #
    # S17 unanswerable/refusal tier: gold is {"insufficient_context": true} with no
    # gold sources. A correct REFUSAL (model insufficient_context=true) scores
    # answer=1.0; any confident/fabricated answer scores 0.0. Source-F1 follows the
    # IR convention prf1(cited, gold=∅): a correct refusal cites nothing -> (∅,∅) ->
    # 1.0 (so refusal items don't tank source metrics); citing any row -> 0.0. The
    # generate.py guard (no citations on non-empty context -> insufficient_context)
    # makes "fabricate-but-cite-nothing" unreachable through the real pipeline.
    # ----------------------------------------------------------------------- #
    if is_refusal_gold(gold):
        ascore = 1.0 if insufficient else 0.0
        ap = ar = af = ascore
        sf = 1.0 if not cited_uids else 0.0
        sp = sr = sf
        detail.update({
            "pred": "REFUSAL" if insufficient else extract_prediction(answer, atype),
            "gold": "REFUSAL", "refusal_gold": True,
            "answer_pr": {"p": ap, "r": ar, "f1": af},
            "source_pr": {"p": sp, "r": sr, "f1": sf},
            "cited_uids": cited_uids,
        })
        answer_correct = insufficient                       # refused correctly
        combined = combined_reward(ascore, sf)
        grounded = answer_correct                            # clean refusal == grounded
        return RewardResult(
            qa_id=qa["id"], answer_type=atype, family=qa.get("family", ""),
            difficulty=qa.get("difficulty", ""), answer_score=ascore,
            answer_correct=answer_correct, source_precision=sp, source_recall=sr,
            source_f1=sf, combined_reward=combined, grounded_correct=grounded,
            insufficient_context=insufficient,
            phrasing_tier=qa.get("phrasing_tier", ""), base_id=qa.get("base_id", ""),
            is_refusal=True, detail=detail,
        )

    pred = extract_prediction(answer, atype)
    detail.update({"pred": pred, "gold": gold})

    if atype == "number":
        ascore = score_number(pred, gold, float(qa.get("tolerance") or 0.0))
        ap = ar = af = ascore
    elif atype == "date":
        ascore = score_date(pred, gold)
        ap = ar = af = ascore
    elif atype == "bool":
        ascore = score_bool(pred, gold)
        ap = ar = af = ascore
    elif atype == "list":
        ap, ar, af = score_list(pred, gold)
        ascore = af
    elif atype == "table":
        ap, ar, af = score_table(pred, gold)
        ascore = af
    else:  # text / free_text
        ap, ar, af = score_text(pred, gold)
        ascore = af
    detail["answer_pr"] = {"p": ap, "r": ar, "f1": af}

    sp, sr, sf = score_sources(cited_uids, qa["gold_source_uids"])
    detail["source_pr"] = {"p": sp, "r": sr, "f1": sf}
    detail["cited_uids"] = cited_uids

    answer_correct = ascore >= CORRECT_BAR.get(atype, 0.999)
    combined = combined_reward(ascore, sf)
    grounded = answer_correct and sr > 0.0

    return RewardResult(
        qa_id=qa["id"],
        answer_type=atype,
        family=qa.get("family", ""),
        difficulty=qa.get("difficulty", ""),
        answer_score=ascore,
        answer_correct=answer_correct,
        source_precision=sp,
        source_recall=sr,
        source_f1=sf,
        combined_reward=combined,
        grounded_correct=grounded,
        insufficient_context=insufficient,
        phrasing_tier=qa.get("phrasing_tier", ""),
        base_id=qa.get("base_id", ""),
        is_refusal=False,
        detail=detail,
    )


__all__ = [
    "score_number", "score_date", "score_bool", "score_list", "score_table",
    "score_text", "score_sources", "combined_reward", "is_refusal_gold",
    "extract_prediction", "score_item", "W_ANSWER", "W_SOURCE", "CORRECT_BAR",
]
