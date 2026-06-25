"""Smoke tests for the agentic/iterative harness (``rag.chat.agent``).

These exercise the LOOP ORCHESTRATION deterministically — query trace, context
accumulation (dedup + renumber), and the answer-or-refine termination — with the two
LLM calls monkeypatched (the query planner and ``generate_answer``). No Ollama / GPU
is touched, so the suite is CI-safe and keeps the laptop cool. The live-LLM behaviour
is measured separately by the node1 benchmark.
"""
from __future__ import annotations

import rag.chat.agent as agent


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #
def _row(uid: str, text: str, cid: int) -> dict:
    return {"row_uid": uid, "text": text, "table_family": "blotter",
            "context_id": cid, "fields": {}, "scores": {},
            "provenance": {"file": "f.xlsx", "sheet": "S", "row": cid}}


def _payload(rows: list[dict]) -> dict:
    return {"query": "q", "semantic_string": "", "parsed_filters": [],
            "results": rows, "context_block": "", "context_index": []}


def _grounded_resp(uid: str) -> dict:
    return {"answer": {"answer_type": "text", "answer_text": "GBP",
                       "source_ids": [1], "insufficient_context": False},
            "citations": [{"context_id": 1, "row_uid": uid}], "context": {}}


def _insufficient_resp() -> dict:
    return {"answer": {"answer_type": "text", "answer_text": "not found",
                       "source_ids": [], "insufficient_context": True},
            "citations": [], "context": {}}


# --------------------------------------------------------------------------- #
# _merge_payload: dedup by row_uid + renumber bracket ids
# --------------------------------------------------------------------------- #
def test_merge_dedup_and_renumber():
    accum: list[dict] = []
    p1 = _payload([_row("u1", "alpha", 1), _row("u2", "beta", 2)])
    m1 = agent._merge_payload(accum, p1, base=p1)
    assert [r["context_id"] for r in m1["results"]] == [1, 2]

    # second round re-surfaces u2 (dup -> dropped) and adds u3
    p2 = _payload([_row("u2", "beta", 1), _row("u3", "gamma", 2)])
    m2 = agent._merge_payload(accum, p2, base=p2)
    uids = [r["row_uid"] for r in m2["results"]]
    assert uids == ["u1", "u2", "u3"]                       # u2 not duplicated
    assert [r["context_id"] for r in m2["results"]] == [1, 2, 3]   # renumbered
    assert m2["context_block"].startswith("[1] ")
    assert len(m2["context_index"]) == 3


def test_merge_respects_cap(monkeypatch):
    monkeypatch.setattr(agent, "_MAX_CTX_ROWS", 2)
    accum: list[dict] = []
    p = _payload([_row("u1", "a", 1), _row("u2", "b", 2), _row("u3", "c", 3)])
    m = agent._merge_payload(accum, p, base=p)
    assert len(m["results"]) == 2                            # capped


# --------------------------------------------------------------------------- #
# the loop: refine then succeed; query trace + rounds captured
# --------------------------------------------------------------------------- #
def test_agent_refines_then_succeeds(monkeypatch):
    queries = iter(["q-initial", "q-refined"])
    monkeypatch.setattr(agent, "_plan_query", lambda *a, **k: next(queries))

    retr_calls: list[str] = []

    def fake_retrieve(q, kk):
        retr_calls.append(q)
        if q == "q-initial":
            return _payload([_row("u-wrong", "irrelevant", 1)])
        return _payload([_row("u-right", "currency GBP", 1)])

    # round 0 (only u-wrong accumulated) -> insufficient; round 1 (u-right) -> grounded
    gen = iter([_insufficient_resp(), _grounded_resp("u-right")])
    monkeypatch.setattr(agent, "generate_answer", lambda *a, **k: next(gen))

    resp = agent.agentic_answer(
        "What is the currency of trade X?", model="fake", k=4, max_iters=3,
        retrieve_fn=fake_retrieve)

    assert resp["query_trace"] == ["q-initial", "q-refined"]
    assert resp["n_rounds"] == 2
    assert resp["answer"]["insufficient_context"] is False
    assert resp["citations"][0]["row_uid"] == "u-right"
    assert retr_calls == ["q-initial", "q-refined"]


def test_agent_terminates_at_max_iters(monkeypatch):
    monkeypatch.setattr(agent, "_plan_query", lambda *a, **k: None)  # planner fails
    monkeypatch.setattr(agent, "generate_answer",
                        lambda *a, **k: _insufficient_resp())
    calls = {"n": 0}

    def fake_retrieve(q, kk):
        calls["n"] += 1
        return _payload([_row("u1", "nope", 1)])

    resp = agent.agentic_answer("unanswerable?", model="fake", k=4, max_iters=3,
                                retrieve_fn=fake_retrieve)
    assert resp["n_rounds"] == 3                       # ran the full budget
    assert len(resp["query_trace"]) == 3
    assert resp["answer"]["insufficient_context"] is True
    # planner returned None -> fell back to the raw question / variations
    assert resp["query_trace"][0] == "unanswerable?"
    assert calls["n"] == 3
