"""Agentic (iterative) RAG over the retrieval payload — a simple ReAct-style loop.

The single-pass ``/chat`` does one retrieve + one generate. ``agentic_answer`` wraps
the SAME pieces in a short, deterministic loop so the local model can *refine its own
search* when the first retrieval does not surface the answer:

    round 0 : LLM reads the QUESTION -> proposes an initial search query
              -> retrieve (``search_with_parse`` via ``build_retrieve_payload``)
    each round:
        merge the retrieved rows into the accumulated context (dedup by row_uid,
        renumber the bracket ids), then ask the model for a grounded ``ChatAnswer``
        over ALL accumulated context (reusing ``generate.generate_answer``):
          (a) a typed, cited answer that is NOT ``insufficient_context`` and resolves
              to >=1 citation  -> DONE, return it; OR
          (b) ``insufficient_context`` / no resolvable citation -> the LLM proposes a
              REFINED follow-up query (different identifier / field / broader) -> loop.
    terminate on a grounded answer or ``max_iters``; on exhaustion return the best
    answer seen (or an ``insufficient_context`` answer).

It returns the SAME ``ChatResponse`` shape as ``generate_answer`` (typed answer +
resolved ``citations[].row_uid`` + the accumulated ``context``) so ``eval/qa/reward.py``
scores it unchanged, plus two extra keys for analysis: ``query_trace`` (the sequence
of queries issued) and ``n_rounds``. Like ``generate_answer`` it **never raises** — any
Ollama/parse failure degrades to a best-effort / insufficient answer.

Everything heavyweight is reused: ``ChatAnswer`` (``rag.chat.schemas``), ``SYS_GROUNDING``
+ ``generate_answer`` (``rag.chat.generate``), and ``build_retrieve_payload``
(``rag.chat.retrieve``). The only new LLM call is the small query planner below.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

from pydantic import BaseModel

from rag.chat.generate import generate_answer
from rag.chat.retrieve import build_retrieve_payload
from rag.chat.schemas import ChatReq
from rag.retrieval.pipeline import DEFAULT_DB

# accumulated-context cap: with k=8 and ~3 rounds we could reach ~24 unique rows;
# cap the grounding prompt so it stays well inside num_ctx (8192) and comparable to
# single-pass. First-seen order is preserved (round-0 / best-query rows first).
_MAX_CTX_ROWS = int(os.environ.get("TABCL_AGENT_MAX_CTX_ROWS", "16"))
_QUERY_NUM_PREDICT = 128

RetrieveFn = Callable[[str, int], dict]


# --------------------------------------------------------------------------- #
# the query planner (the only new LLM call; the answer step reuses generate.py)
# --------------------------------------------------------------------------- #
class AgentQuery(BaseModel):
    """The planner's structured output. ``query`` is REQUIRED (no default) so the
    constrained decoder keeps it in the schema's ``required`` list — a defaulted
    field is liable to be omitted under ``format=`` (the S13 ``answer_text`` lesson)."""
    query: str


_SYS_QUERY = (
    "You are a retrieval query planner for a search engine over financial / legal "
    "spreadsheet rows. Given the user's QUESTION, output ONE short search query that "
    "will retrieve the row(s) containing the answer.\n"
    "RULES:\n"
    "1. Copy every identifier VERBATIM — trade ids, instrument ids, ISIN, CUSIP, LEI, "
    "counterparty / company names, dates — exactly as written in the question.\n"
    "2. Keep the key entity together with the field being asked about.\n"
    "3. Do NOT answer the question; output only a search query.\n"
    "Respond with JSON only: {\"query\": \"...\"}."
)


def _plan_query(question: str, *, model: str, tried: list[str],
                temperature: float = 0.0) -> Optional[str]:
    """Ask the LLM for a search query (initial if ``tried`` is empty, else refined).

    Returns a non-empty query string, or ``None`` on any failure (caller falls back
    to the raw question / a tried query)."""
    if not tried:
        user = (
            f"QUESTION: {question.strip()}\n\n"
            "Write the initial search query (keywords + every identifier verbatim). "
            "Respond with JSON only."
        )
    else:
        tried_block = "\n".join(f"  - {q}" for q in tried)
        user = (
            f"QUESTION: {question.strip()}\n\n"
            f"Queries already tried (they did NOT surface a row that answers it):\n"
            f"{tried_block}\n\n"
            "Write a DIFFERENT search query: try the OTHER identifier in the question, "
            "a synonym for the field asked about, or drop a constraint to broaden the "
            "search. Do not repeat a tried query. Respond with JSON only."
        )
    messages = [{"role": "system", "content": _SYS_QUERY},
                {"role": "user", "content": user}]
    try:
        import ollama
        resp = ollama.chat(
            model=model, messages=messages,
            format=AgentQuery.model_json_schema(),
            options={"temperature": temperature, "num_ctx": 4096,
                     "num_predict": _QUERY_NUM_PREDICT},
        )
        q = AgentQuery.model_validate_json(resp["message"]["content"]).query.strip()
        return q or None
    except Exception as e:  # ollama down / bad JSON — caller has a fallback
        print(f"[agent] query planner failed ({type(e).__name__}: {e}) -> fallback")
        return None


# --------------------------------------------------------------------------- #
# context accumulation (dedup by row_uid, renumber bracket ids)
# --------------------------------------------------------------------------- #
def _ctx_line(i: int, row: dict) -> str:
    """The numbered grounding line — identical format to ``retrieve.build_retrieve_payload``."""
    prov = row.get("provenance", {}) or {}
    return (f"[{i}] (file={prov.get('file')} sheet={prov.get('sheet')} "
            f"row={prov.get('row')} uid={row.get('row_uid')}) {row.get('text')}")


def _merge_payload(accum: list[dict], payload: dict, base: dict) -> dict:
    """Add ``payload`` rows to ``accum`` (first-seen wins, capped) and rebuild a
    retrieve-shaped dict with fresh 1..N bracket ids over the accumulated rows."""
    seen = {r.get("row_uid") for r in accum}
    for r in payload.get("results", []) or []:
        uid = r.get("row_uid")
        if uid and uid not in seen and len(accum) < _MAX_CTX_ROWS:
            seen.add(uid)
            accum.append(r)

    results: list[dict] = []
    ctx_lines: list[str] = []
    ctx_index: list[dict] = []
    for i, r in enumerate(accum, start=1):
        rr = dict(r)
        rr["context_id"] = i
        results.append(rr)
        ctx_lines.append(_ctx_line(i, rr))
        prov = rr.get("provenance", {}) or {}
        ctx_index.append({
            "context_id": i, "row_uid": rr.get("row_uid"),
            "file": prov.get("file"), "sheet": prov.get("sheet"),
            "row": prov.get("row"), "table_family": rr.get("table_family"),
        })
    return {
        "query": base.get("query", ""),
        "semantic_string": base.get("semantic_string", ""),
        "parsed_filters": base.get("parsed_filters", []),
        "results": results,
        "context_block": "\n".join(ctx_lines),
        "context_index": ctx_index,
    }


# --------------------------------------------------------------------------- #
# the agentic loop
# --------------------------------------------------------------------------- #
def agentic_answer(question: str, *, model: str = "llama3:latest", k: int = 8,
                   max_iters: int = 3, device: str = "cuda",
                   use_tabicl: bool = False, use_reranker: bool = True,
                   use_llm: bool = True, db_path: str = DEFAULT_DB,
                   query_model: Optional[str] = None,
                   retrieve_fn: Optional[RetrieveFn] = None,
                   temperature: float = 0.0) -> dict:
    """Iterative retrieve+refine answer. Returns a ``ChatResponse`` dict (scored by
    ``reward.py`` unchanged) augmented with ``query_trace`` and ``n_rounds``.

    ``retrieve_fn(query, k) -> retrieve_payload`` lets a caller inject retrieval
    (e.g. the live server's ``/retrieve`` so the loaded index is reused on node1);
    the default retrieves in-process via ``build_retrieve_payload``.
    """
    qmodel = query_model or model
    if retrieve_fn is None:
        def retrieve_fn(q: str, kk: int) -> dict:  # noqa: ANN001
            return build_retrieve_payload(
                q, k=kk, use_tabicl=use_tabicl, use_reranker=use_reranker,
                use_llm=use_llm, device=device, db_path=db_path)

    trace: list[str] = []
    accum: list[dict] = []
    last_resp: Optional[dict] = None
    n_rounds = 0

    for it in range(max(1, max_iters)):
        # --- propose a query (initial or refined); fall back to the raw question ---
        q = _plan_query(question, model=qmodel, tried=trace, temperature=temperature)
        if not q or q in trace:
            q = question if question not in trace else f"{question} (round {it + 1})"
        trace.append(q)
        n_rounds += 1

        # --- retrieve + accumulate ---
        try:
            payload = retrieve_fn(q, k)
        except Exception as e:                       # retrieval failure -> skip round
            print(f"[agent] retrieve failed for {q!r} ({type(e).__name__}: {e})")
            payload = {"results": []}
        merged = _merge_payload(accum, payload, base=payload)

        # --- ground an answer over ALL accumulated context (reuse generate.py) ---
        req = ChatReq(question=question, k=k, model=model, temperature=temperature,
                      use_tabicl=use_tabicl, use_reranker=use_reranker, use_llm=use_llm)
        resp = generate_answer(req, merged, model=model, device=device)
        last_resp = resp

        ans = resp.get("answer", {}) or {}
        grounded = (not ans.get("insufficient_context")) and bool(resp.get("citations"))
        if grounded:
            resp["query_trace"] = trace
            resp["n_rounds"] = n_rounds
            return resp

    # exhausted: return the last (most-accumulated) answer, flag-as-is
    resp = last_resp or generate_answer(
        ChatReq(question=question, k=k, model=model), {"context_index": [], "results": []},
        model=model, device=device)
    resp["query_trace"] = trace
    resp["n_rounds"] = n_rounds
    return resp


__all__ = ["agentic_answer", "AgentQuery"]
