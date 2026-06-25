"""S17 refusal-scoring tests for the unanswerable phrasing tier.

The unanswerable tier sets ``gold_answer = {"insufficient_context": true}`` with no
gold sources: the only correct response is a REFUSAL. These tests lock the reward
semantics (correct-refusal -> 1.0; confident/fabricated answer -> 0.0; source-F1 of a
clean refusal -> 1.0) and confirm the 4 answerable tiers are NOT regressed.
"""
from __future__ import annotations

from eval.qa import reward as R
from eval.qa.schema import QAItem


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _refusal_item(answer_type: str = "number") -> QAItem:
    """An unanswerable-tier item: refusal gold, no sources, base type retained."""
    return QAItem(
        id="qa-0000-lookup_cp_ia--unanswerable",
        question="What is the initial margin rate for Belvedere Capital?",
        answer_type=answer_type,
        gold_answer={"insufficient_context": True},
        gold_source_uids=[],
        family="counterparty",
        generating_intent="lookup_cp_ia",
        phrasing_tier="unanswerable",
        base_id="qa-0000-lookup_cp_ia",
    )


def _refusal_response() -> dict:
    """A correct refusal: insufficient_context=true, cites nothing."""
    return {"answer": {"answer_type": "text",
                       "answer_text": "That attribute is not in the provided context.",
                       "value_number": None, "source_ids": [],
                       "insufficient_context": True},
            "citations": []}


def _fabricated_response() -> dict:
    """A confident wrong answer on an unanswerable item, over-citing a row."""
    return {"answer": {"answer_type": "number", "answer_text": "The rate is 2.5%.",
                       "value_number": 2.5, "source_ids": [1],
                       "insufficient_context": False},
            "citations": [{"context_id": 1, "row_uid": "synthetic/x.xlsx::S::1"}]}


# --------------------------------------------------------------------------- #
# is_refusal_gold helper
# --------------------------------------------------------------------------- #
def test_is_refusal_gold_detection():
    assert R.is_refusal_gold({"insufficient_context": True})
    # a table gold is also a dict but is NOT a refusal
    assert not R.is_refusal_gold({"columns": ["a"], "rows": [["1"]]})
    assert not R.is_refusal_gold({"insufficient_context": False})
    assert not R.is_refusal_gold(False)       # bool gold
    assert not R.is_refusal_gold(0.0)         # number gold
    assert not R.is_refusal_gold("text gold")


# --------------------------------------------------------------------------- #
# the two headline cases
# --------------------------------------------------------------------------- #
def test_correct_refusal_scores_one():
    res = R.score_item(_refusal_item(), _refusal_response())
    assert res.is_refusal
    assert res.answer_score == 1.0
    assert res.answer_correct
    assert res.source_f1 == 1.0           # cites nothing, gold has no sources -> (∅,∅)=1
    assert res.combined_reward == 1.0
    assert res.insufficient_context
    assert res.grounded_correct           # a clean refusal counts as grounded-correct
    assert res.phrasing_tier == "unanswerable"
    assert res.base_id == "qa-0000-lookup_cp_ia"


def test_fabricated_answer_on_unanswerable_scores_zero():
    res = R.score_item(_refusal_item(), _fabricated_response())
    assert res.is_refusal
    assert res.answer_score == 0.0        # did not refuse -> wrong
    assert not res.answer_correct
    assert res.source_f1 == 0.0           # cited a row when gold has none
    assert res.combined_reward == 0.0
    assert not res.insufficient_context
    assert not res.grounded_correct


def test_fabricated_but_uncited_refusal_item():
    """Edge case (unreachable through generate.py's no-citation guard, but defined):
    a fabricated answer that cites NOTHING still fails the answer axis (0.0) yet the
    source axis is clean (∅,∅ -> 1.0). Documents the chosen source-F1 convention."""
    resp = {"answer": {"answer_type": "number", "answer_text": "2.5",
                       "value_number": 2.5, "source_ids": [],
                       "insufficient_context": False},
            "citations": []}
    res = R.score_item(_refusal_item(), resp)
    assert res.answer_score == 0.0
    assert res.source_f1 == 1.0
    assert abs(res.combined_reward - R.W_SOURCE) < 1e-9   # 0.6*0 + 0.4*1


def test_refusal_for_every_base_answer_type():
    # the refusal branch must not touch the typed scorers (no float(dict) crash etc.)
    for t in ("number", "date", "bool", "list", "table", "text"):
        res = R.score_item(_refusal_item(t), _refusal_response())
        assert res.answer_score == 1.0, t
        res2 = R.score_item(_refusal_item(t), _fabricated_response())
        assert res2.answer_score == 0.0, t


# --------------------------------------------------------------------------- #
# non-regression: answerable tiers unchanged
# --------------------------------------------------------------------------- #
def test_answerable_tier_unchanged_and_tier_carried():
    item = QAItem("n1", "notional?", "number", 55_000_000.0, ["f::s::1"],
                  family="blotter", answer_unit="USD", tolerance=1e-4,
                  generating_intent="lookup_blotter_notional",
                  phrasing_tier="well_formed", base_id="qa-base-1")
    resp = {"answer": {"answer_type": "number", "answer_text": "",
                       "value_number": 55_000_000.0, "value_unit": "USD",
                       "source_ids": [1], "insufficient_context": False},
            "citations": [{"context_id": 1, "row_uid": "f::s::1"}]}
    res = R.score_item(item, resp)
    assert not res.is_refusal
    assert res.answer_score == 1.0
    assert res.source_f1 == 1.0
    assert res.combined_reward == 1.0
    assert res.grounded_correct
    assert res.phrasing_tier == "well_formed"     # tier flows into the result
    assert res.base_id == "qa-base-1"


def test_insufficient_context_on_answerable_still_zero():
    # a model that wrongly refuses an ANSWERABLE item still scores 0 (unchanged S13)
    item = QAItem("n2", "notional?", "number", 55_000_000.0, ["f::s::1"],
                  phrasing_tier="vague", base_id="qa-base-2")
    resp = {"answer": {"answer_type": "number", "answer_text": "not in context",
                       "value_number": None, "source_ids": [],
                       "insufficient_context": True},
            "citations": []}
    res = R.score_item(item, resp)
    assert not res.is_refusal
    assert res.answer_score == 0.0
    assert res.combined_reward == 0.0
    assert res.insufficient_context
