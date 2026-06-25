"""Grounded structured generation over a retrieval payload.

``generate_answer`` mirrors the local-LLM pattern in ``rag/query/parser.py::_ollama_pass``:
a single ``ollama.chat`` call with ``format=ChatAnswer.model_json_schema()`` and
``temperature=0`` (schema-constrained decoding). It then makes the answer trustworthy:

* **validate** the JSON against ``ChatAnswer`` (constrained decoding guarantees valid
  JSON syntax, NOT correct values — so we still validate);
* **clamp** ``source_ids`` to the valid bracket range ``[1..N]`` and **resolve** them
  to real ``row_uid``/provenance by lookup, so fabricated citations are impossible;
* **enforce** that only the typed value field matching ``answer_type`` is populated;
* **graceful fallback** — if Ollama is down or returns unparseable JSON, return a
  ``text`` answer with ``insufficient_context=true`` and ``llm_available=false``.
  This function NEVER raises (the endpoint must answer HTTP 200, never 500).
"""
from __future__ import annotations

import os
import re
from typing import Optional

# Cap generation length: the 8B otherwise fills num_ctx with a degenerate, looping
# table/list (~160-180 s/request). Our answers (incl. small tables) fit easily;
# over-long output is truncated -> validation fails -> graceful insufficient_context.
_NUM_PREDICT = int(os.environ.get("TABCL_CHAT_NUM_PREDICT", "512"))

from rag.chat.prompts import SYS_GROUNDING, format_context
from rag.chat.schemas import (
    ChatAnswer, ChatReq, ChatResponse, Citation, TYPE_FIELD,
)

# valid roles for prior turns passed straight to ollama
_HISTORY_ROLES = {"user", "assistant"}

# C0 control chars except TAB/LF/CR — an 8B model intermittently emits a raw one
# inside answer_text, which breaks strict json.loads for downstream consumers.
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# a number embedded anywhere in a serialized row's text (comma-grouped or raw).
_NUM_TOK_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")


def sanitize_text(s: Optional[str]) -> Optional[str]:
    """Strip raw C0 control chars (keep \\t \\n \\r) so answer_text is JSON-safe."""
    if not isinstance(s, str):
        return s
    return _CTRL_RE.sub(" ", s)


def _canon_sub(v) -> str:
    return re.sub(r"[^a-z0-9]", "", str(v).lower())


def _row_has_number(text: str, value: float,
                    rel: float = 1e-4, abs_floor: float = 0.5) -> bool:
    """True if any number in ``text`` equals ``value`` (tolerant to the serializer's
    comma-grouping + ``:,.0f`` integer rounding). ``abs_floor`` (0.5) absorbs the
    rounding so the true source row is never dropped."""
    from rag.ingest.spreadsheet_loader import parse_number
    tol = max(rel * abs(value), abs_floor)
    for m in _NUM_TOK_RE.finditer(text or ""):
        n = parse_number(m.group(0))
        if n is not None and abs(float(n) - float(value)) <= tol:
            return True
    return False


def grounded_source_ids(answer: dict, retrieved: dict) -> list[int]:
    """Restrict ``source_ids`` to the context rows whose serialized text actually
    contains the emitted answer value (value-substring grounding).

    Mitigates the persistent, prompt-level **over-citation** (a single-row number
    answer citing ``[1,2,3,4]``) that depresses source-F1. It is **recall-safe**:
    if no cited row matches the value (e.g. text/bool answers with no clean value,
    or a formatting edge case) the original ``source_ids`` are returned unchanged,
    so a real source is never dropped — the filter can only raise precision.
    """
    sids: list[int] = []
    for s in (answer.get("source_ids") or []):
        try:
            sids.append(int(s))
        except (TypeError, ValueError):
            continue
    if len(sids) <= 1:
        return sids
    atype = answer.get("answer_type")
    text_by_id = {r.get("context_id"): (r.get("text") or "")
                  for r in retrieved.get("results", [])}

    def _matches(cid: int) -> bool:
        text = text_by_id.get(cid, "")
        if atype == "number":
            v = answer.get("value_number")
            return v is not None and _row_has_number(text, float(v))
        if atype == "date":
            v = answer.get("value_date")
            return bool(v) and str(v).strip() in text
        if atype == "list":
            ctext = _canon_sub(text)
            return any(_canon_sub(x) and _canon_sub(x) in ctext
                       for x in (answer.get("value_list") or []))
        if atype == "table":
            ctext = _canon_sub(text)
            cells: list = []
            for row in ((answer.get("value_table") or {}).get("rows") or []):
                cells += (row.get("cells") if isinstance(row, dict) else row) or []
            return any(_canon_sub(c) and _canon_sub(c) in ctext for c in cells)
        return True            # text / bool: no clean value to match -> keep

    kept = [s for s in sids if _matches(s)]
    return kept if kept else sids


def _call_ollama(model: str, messages: list[dict], temperature: float) -> ChatAnswer:
    """One schema-constrained chat call. Raises on any failure (caller handles it)."""
    import ollama

    resp = ollama.chat(
        model=model,
        messages=messages,
        format=ChatAnswer.model_json_schema(),
        options={"temperature": temperature, "num_ctx": 8192,
                 "num_predict": _NUM_PREDICT},
    )
    content = resp["message"]["content"]
    return ChatAnswer.model_validate_json(content)


def _clamp_source_ids(ids: list[int], n: int) -> list[int]:
    """Keep only in-range bracket numbers (1..n), de-duplicated, order preserved."""
    seen: set[int] = set()
    out: list[int] = []
    for s in ids or []:
        try:
            si = int(s)
        except (TypeError, ValueError):
            continue
        if 1 <= si <= n and si not in seen:
            seen.add(si)
            out.append(si)
    return out


def _enforce_typed_field(ans: ChatAnswer) -> None:
    """Null out every typed value field that does not match ``answer_type``.

    Keeps the contract clean for the QA reward: a ``number`` answer never carries a
    stray ``value_list`` etc. ``answer_text`` is always allowed (human-readable).
    """
    keep = TYPE_FIELD.get(ans.answer_type, "answer_text")
    for field in ("value_number", "value_unit", "value_date",
                  "value_list", "value_table"):
        if field == keep:
            continue
        # value_unit legitimately accompanies value_number
        if field == "value_unit" and keep == "value_number":
            continue
        setattr(ans, field, None)


def _resolve_citations(source_ids: list[int], retrieved: dict) -> list[Citation]:
    """Map clamped bracket numbers back to real source rows by lookup."""
    by_id_idx = {e["context_id"]: e for e in retrieved.get("context_index", [])}
    by_id_row = {r.get("context_id"): r for r in retrieved.get("results", [])}
    out: list[Citation] = []
    for sid in source_ids:
        entry = by_id_idx.get(sid)
        if entry is None:
            continue
        row = by_id_row.get(sid, {})
        out.append(Citation(
            context_id=sid,
            row_uid=entry["row_uid"],
            file=entry.get("file"),
            sheet=entry.get("sheet"),
            row=entry.get("row"),
            table_family=entry.get("table_family"),
            text=row.get("text"),
        ))
    return out


def _fallback_answer(reason: str) -> ChatAnswer:
    return ChatAnswer(
        answer_type="text",
        answer_text=(
            "The local language model is unavailable or returned an invalid "
            f"response ({reason}); no grounded answer could be produced."
        ),
        source_ids=[],
        insufficient_context=True,
    )


def generate_answer(req: ChatReq, retrieved: dict, *, model: str,
                    device: str) -> dict:
    """Produce a grounded ``ChatResponse`` (returned as a dict ready for JSON).

    Never raises: any Ollama/parse failure degrades to an ``insufficient_context``
    text answer with ``llm_available=false``.
    """
    context_index = retrieved.get("context_index", [])
    n = len(context_index)

    # assemble messages: system + prior history + (context + question)
    messages: list[dict] = [{"role": "system", "content": SYS_GROUNDING}]
    for turn in (req.history or []):
        role = turn.role if turn.role in _HISTORY_ROLES else "user"
        messages.append({"role": role, "content": turn.content})
    messages.append({
        "role": "user",
        "content": format_context(req.question, retrieved.get("context_block", "")),
    })

    llm_available = True
    try:
        answer = _call_ollama(model, messages, req.temperature)
    except Exception as e:  # Ollama down / bad JSON / validation error
        print(f"[chat] Ollama unavailable or invalid output "
              f"({type(e).__name__}: {e}) -> insufficient_context fallback")
        answer = _fallback_answer(type(e).__name__)
        llm_available = False

    # mechanical post-processing (only when the LLM actually produced an answer)
    if llm_available:
        answer.source_ids = _clamp_source_ids(answer.source_ids, n)
        _enforce_typed_field(answer)
        answer.answer_text = sanitize_text(answer.answer_text) or ""
        # value-substring grounding: drop over-cited rows that do not contain the
        # emitted value. OPT-IN (default OFF): the S13 QA eval showed it slightly
        # LOWERS source recall/F1 (0.637->0.621) — number rounding + partial list
        # matches drop some true citations — so it is not a net win as implemented.
        # Kept available behind an env flag for further tuning.
        if os.environ.get("TABCL_ENABLE_VALUE_GROUNDING") == "1":
            answer.source_ids = grounded_source_ids(answer.model_dump(), retrieved)
        # no resolvable citations on a non-empty context is a strong ungrounded
        # signal -> prefer insufficient_context (do not fabricate grounding)
        if n > 0 and not answer.source_ids and not answer.insufficient_context:
            answer.insufficient_context = True

    citations = _resolve_citations(answer.source_ids, retrieved)

    resp = ChatResponse(
        question=req.question,
        model=model,
        device=device,
        answer=answer,
        citations=citations,
        context=retrieved,
        llm_available=llm_available,
    )
    return resp.model_dump()


__all__ = ["generate_answer", "grounded_source_ids", "sanitize_text"]
