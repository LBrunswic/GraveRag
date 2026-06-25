"""Reward round-trip + injected-error tests.

Round-trip: feeding the gold back as the prediction must score 1.0 for EVERY
answer_type (answer + source_F1 + combined). Injected errors must degrade the
right component: a number just outside tolerance -> 0; a list missing one item ->
F1 < 1; a wrong cited uid -> source precision drops.
"""
from __future__ import annotations

from eval.qa import reward as R
from eval.qa.schema import QAItem


# --------------------------------------------------------------------------- #
# helpers: build a "perfect" /chat response from a QAItem's gold
# --------------------------------------------------------------------------- #
def _citations(uids):
    return [{"context_id": i + 1, "row_uid": u} for i, u in enumerate(uids)]


def _perfect_answer(item: QAItem) -> dict:
    a = {"answer_type": item.answer_type, "answer_text": "",
         "source_ids": list(range(1, len(item.gold_source_uids) + 1)),
         "insufficient_context": False}
    t = item.answer_type
    if t == "number":
        a["value_number"] = item.gold_answer
        a["value_unit"] = item.answer_unit
    elif t == "date":
        a["value_date"] = item.gold_answer
    elif t == "bool":
        a["answer_text"] = "Yes, it applies." if item.gold_answer else "No, it does not."
    elif t == "list":
        a["value_list"] = list(item.gold_answer)
    elif t == "table":
        cols = item.gold_answer["columns"]
        a["value_table"] = {"columns": cols,
                            "rows": [{"cells": [str(c) for c in row]}
                                     for row in item.gold_answer["rows"]]}
    else:
        a["answer_text"] = item.gold_answer
    return a


def _resp(item: QAItem, answer: dict, cited_uids=None) -> dict:
    uids = item.gold_source_uids if cited_uids is None else cited_uids
    return {"answer": answer, "citations": _citations(uids)}


# --------------------------------------------------------------------------- #
# one representative QAItem per answer_type
# --------------------------------------------------------------------------- #
def _items() -> list[QAItem]:
    return [
        QAItem("n1", "notional?", "number", 55_000_000.0, ["f::s::1"],
               family="blotter", answer_unit="USD", tolerance=1e-4,
               generating_intent="lookup_blotter_notional"),
        QAItem("d1", "maturity?", "date", "2027-03-19", ["f::s::2"],
               family="term_sheet", generating_intent="lookup_ts_maturity"),
        QAItem("b1", "csa?", "bool", True, ["f::s::3"],
               family="counterparty", generating_intent="lookup_cp_csa"),
        QAItem("l1", "ids?", "list", ["TS-0001", "TS-0002", "TS-0003"],
               ["f::s::4", "f::s::5", "f::s::6"], family="term_sheet",
               generating_intent="list_ts_by_product_ccy"),
        QAItem("t1", "table?", "table",
               {"columns": ["instrument_id", "fixed_rate", "maturity_date"],
                "rows": [["TS-0001", "1.5", "2030-01-01"],
                         ["TS-0002", "2.0", "2031-06-30"]]},
               ["f::s::7", "f::s::8"], family="term_sheet",
               generating_intent="table_ts_by_product_ccy"),
        QAItem("x1", "comment?", "text", "rolled from prior quarter, netting applied",
               ["f::s::9"], family="blotter", generating_intent="ft_blotter_comment"),
    ]


# --------------------------------------------------------------------------- #
# round-trip: gold-as-prediction -> reward 1.0 for every type
# --------------------------------------------------------------------------- #
def test_roundtrip_all_types():
    for item in _items():
        res = R.score_item(item, _resp(item, _perfect_answer(item)))
        assert res.answer_score == 1.0, f"{item.answer_type}: answer {res.answer_score}"
        assert res.source_f1 == 1.0, f"{item.answer_type}: source_f1 {res.source_f1}"
        assert res.combined_reward == 1.0, f"{item.answer_type}: combined {res.combined_reward}"
        assert res.answer_correct and res.grounded_correct
        assert not res.insufficient_context


def test_number_formatting_drift_still_correct():
    # "55,000,000" string + a stray .0 must still match the float gold within tol
    item = _items()[0]
    a = _perfect_answer(item)
    a["value_number"] = None
    a["answer_text"] = "The notional is 55,000,000 USD."
    res = R.score_item(item, _resp(item, a))
    assert res.answer_score == 1.0


# --------------------------------------------------------------------------- #
# injected errors
# --------------------------------------------------------------------------- #
def test_number_just_outside_tolerance_zero():
    item = _items()[0]                       # gold 55,000,000, rel tol 1e-4 -> +-5500
    a = _perfect_answer(item)
    a["value_number"] = 55_000_000.0 + 6000  # outside the band
    res = R.score_item(item, _resp(item, a))
    assert res.answer_score == 0.0
    assert not res.answer_correct
    # source still perfect -> combined is exactly the source weight
    assert abs(res.combined_reward - R.W_SOURCE) < 1e-9


def test_list_missing_one_f1_below_one():
    item = _items()[3]
    a = _perfect_answer(item)
    a["value_list"] = ["TS-0001", "TS-0002"]   # dropped TS-0003
    res = R.score_item(item, _resp(item, a))
    assert 0.0 < res.answer_score < 1.0
    assert not res.answer_correct


def test_wrong_source_uid_drops_precision():
    item = _items()[0]
    res = R.score_item(item, _resp(item, _perfect_answer(item),
                                   cited_uids=["WRONG::uid::0"]))
    assert res.source_precision == 0.0
    assert res.source_recall == 0.0
    assert res.answer_score == 1.0          # answer itself is still correct
    assert not res.grounded_correct          # but it is not grounded


def test_table_cell_error_below_one():
    item = _items()[4]
    a = _perfect_answer(item)
    a["value_table"]["rows"][0]["cells"][1] = "9.9"   # wrong fixed_rate cell
    res = R.score_item(item, _resp(item, a))
    assert 0.0 < res.answer_score < 1.0


def test_bool_negation_not_in_place_scores_false():
    # gold False; the chatbot answers as free text containing the substring
    # "in place" inside "not in place" — must NOT be mis-extracted as True.
    item = QAItem("b2", "csa?", "bool", False, ["f::s::3"],
                  family="counterparty", generating_intent="lookup_cp_csa")
    a = {"answer_type": "text", "answer_text": "No, a CSA is not in place for them.",
         "source_ids": [1], "insufficient_context": False}
    res = R.score_item(item, _resp(item, a))
    assert res.answer_score == 1.0, "negated bool answer should score correct (False)"
    assert res.answer_correct


def test_bool_affirmative_scores_true():
    item = QAItem("b3", "csa?", "bool", True, ["f::s::3"],
                  family="counterparty", generating_intent="lookup_cp_csa")
    a = {"answer_type": "text", "answer_text": "Yes, a CSA is in place.",
         "source_ids": [1], "insufficient_context": False}
    res = R.score_item(item, _resp(item, a))
    assert res.answer_score == 1.0


def test_insufficient_context_flagged_and_zero():
    item = _items()[0]
    a = {"answer_type": "number", "answer_text": "not in context",
         "value_number": None, "source_ids": [], "insufficient_context": True}
    res = R.score_item(item, {"answer": a, "citations": []})
    assert res.insufficient_context
    assert res.answer_score == 0.0
    assert res.combined_reward == 0.0


# --------------------------------------------------------------------------- #
# S13 over-citation mitigation: value-substring citation grounding
# --------------------------------------------------------------------------- #
def _retrieved(rows):  # rows: list[(context_id, text)]
    return {"results": [{"context_id": cid, "text": t} for cid, t in rows]}


def test_grounded_source_ids_drops_over_citation_number():
    from rag.chat.generate import grounded_source_ids
    # answer 3,600,000; only row 4 contains it (comma-grouped, as the serializer
    # writes amounts). Over-cited [1,2,3,4] -> filtered to [4].
    ans = {"answer_type": "number", "value_number": 3_600_000.0,
           "source_ids": [1, 2, 3, 4]}
    ctx = _retrieved([(1, "notional: 4,800,000 USD"),
                      (2, "market value: 120,000"),
                      (3, "spread bps: 150"),
                      (4, "market value: 3,600,000 USD book GOVT")])
    assert grounded_source_ids(ans, ctx) == [4]


def test_grounded_source_ids_recall_safe_noop():
    from rag.chat.generate import grounded_source_ids
    # value present in NO cited row's text -> keep the original ids (never empty).
    ans = {"answer_type": "number", "value_number": 999.0, "source_ids": [1, 2]}
    ctx = _retrieved([(1, "notional: 4,800,000"), (2, "market value: 120,000")])
    assert grounded_source_ids(ans, ctx) == [1, 2]


def test_grounded_source_ids_list_keeps_value_rows():
    from rag.chat.generate import grounded_source_ids
    ans = {"answer_type": "list", "value_list": ["TS-0001", "TS-0002"],
           "source_ids": [1, 2, 3]}
    ctx = _retrieved([(1, "instrument id: TS-0001"),
                      (2, "instrument id: TS-0002"),
                      (3, "instrument id: TS-0099")])
    assert grounded_source_ids(ans, ctx) == [1, 2]


def test_sanitize_text_strips_control_chars():
    from rag.chat.generate import sanitize_text
    assert "\x07" not in sanitize_text("ok\x07value")
    assert sanitize_text("keep\ttab\nnl") == "keep\ttab\nnl"
