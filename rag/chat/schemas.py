"""Pydantic schemas for the RAG-fetch (`/retrieve`) and grounded-chat (`/chat`) APIs.

This module is the **API contract** that the S13 QA-reward sprint depends on, so it is
kept deliberately small, flat and stable:

* ``RetrieveReq`` / ``ChatReq``      — request bodies.
* ``RetrieveResponse``               — numbered, citable retrieval payload.
* ``ChatAnswer``                     — the schema-constrained LLM answer
  (``format=ChatAnswer.model_json_schema()``). It is a single union over five
  ``answer_type`` values with one typed value field each + ``source_ids`` (bracket
  indices into the context) + ``insufficient_context``. **The chatbot extracts
  verbatim and never computes** (no aggregates this phase).
* ``ChatResponse``                   — the wrapped reply: the ``ChatAnswer`` plus the
  resolved ``citations`` (``source_ids`` -> ``row_uid``/provenance), the retrieval
  ``context`` it was grounded on, and ``llm_available``.

Design rationale (chat-agent-expert KB, entry 2026-06-23):
* **Cite-by-index is mechanical, not trust-based** — the model may only reference a
  source by its bracket integer; ``generate.py`` clamps ``source_ids`` to the valid
  range and resolves them to ``row_uid`` by lookup, so fabricated citations are
  structurally impossible.
* **``value_table`` is kept FLAT** (``columns: [str]`` + ``rows: [{cells: [str]}]``)
  rather than a list of per-row objects with named keys: lists/nested/composite
  objects are the dominant structured-output failure mode for ~8B local models
  (StructuredRAG benchmarks Llama-3-8B at 82.55% avg success, 0-100% range), so we
  minimise nesting depth.
"""
from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, Field

AnswerType = Literal["number", "date", "list", "table", "text"]


# --------------------------------------------------------------------------- #
# requests
# --------------------------------------------------------------------------- #
class RetrieveReq(BaseModel):
    """Body for ``POST /retrieve`` (RAG-fetch: numbered, citable rows, no LLM)."""
    query: str
    k: int = 8
    use_tabicl: bool = False
    use_reranker: bool = True
    use_llm: bool = True


class ChatTurn(BaseModel):
    """One prior conversation turn (role is normalised to user/assistant)."""
    role: str
    content: str


class ChatReq(BaseModel):
    """Body for ``POST /chat`` (grounded structured answer over retrieved rows)."""
    question: str
    history: Optional[list[ChatTurn]] = None
    k: int = 8
    model: Optional[str] = None          # per-request override (e.g. "llama3.2:3b")
    temperature: float = 0.0
    use_tabicl: bool = False
    use_reranker: bool = True
    use_llm: bool = True


# --------------------------------------------------------------------------- #
# retrieval payload
# --------------------------------------------------------------------------- #
class ContextIndexEntry(BaseModel):
    """A location pointer for one numbered context row (citation-first design).

    ``context_id`` is the 1-based bracket number the LLM cites; the rest resolve it
    back to a real, verifiable source row.
    """
    context_id: int
    row_uid: str
    file: Optional[str] = None
    sheet: Optional[str] = None
    row: Optional[int] = None
    table_family: Optional[str] = None


class RetrieveResponse(BaseModel):
    """``POST /retrieve`` payload: the same rows ``/search`` returns, each tagged with
    a 1-based ``context_id``, plus a numbered ``context_block`` (the grounding prompt
    text) and a ``context_index`` of location pointers.

    ``results`` are left as plain dicts (the shaped ``/search`` row: rank, row_uid,
    table_family/table_id, text, typed ``fields``, ``provenance``, per-channel
    ``scores`` + ``context_id``) so arbitrary typed cell values pass through cleanly.
    """
    query: str
    semantic_string: str = ""
    parsed_filters: list[dict] = Field(default_factory=list)
    results: list[dict] = Field(default_factory=list)
    context_block: str = ""
    context_index: list[ContextIndexEntry] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# the schema-constrained LLM answer (CONTRACT — S13 depends on this)
# --------------------------------------------------------------------------- #
class TableRow(BaseModel):
    cells: list[str] = Field(default_factory=list)


class FlatTable(BaseModel):
    """A small verbatim table, kept FLAT for 8B structured-output reliability."""
    columns: list[str] = Field(default_factory=list)
    rows: list[TableRow] = Field(default_factory=list)


class ChatAnswer(BaseModel):
    """The structured, grounded answer the local LLM must emit (``format=`` schema).

    Exactly one ``value_*`` field is meaningful, selected by ``answer_type``:
      * ``number`` -> ``value_number`` (+ optional ``value_unit``, e.g. a currency).
      * ``date``   -> ``value_date`` (ISO ``YYYY-MM-DD`` copied verbatim).
      * ``list``   -> ``value_list``.
      * ``table``  -> ``value_table`` (flat columns + rows-of-cells).
      * ``text``   -> ``answer_text`` only.
    ``source_ids`` are the bracket numbers ``[i]`` of the context rows actually used
    (cite every used row). ``insufficient_context=True`` when the answer is not
    present in the numbered context — then no value is fabricated.
    """
    answer_type: AnswerType
    # REQUIRED (no default): with format=json_schema, a defaulted field is treated
    # as optional and the 8B simply OMITS it — so text/bool answers came back with
    # an empty answer_text (the value fields aren't used for those types). Marking
    # it required puts it in the schema's `required` list, forcing the constrained
    # decoder to emit the verbatim answer. Number/date/list still ride their typed
    # value field; answer_text now ALSO always carries the concise human answer.
    answer_text: str
    value_number: Optional[float] = None
    value_unit: Optional[str] = None
    value_date: Optional[str] = None
    value_list: Optional[list[str]] = None
    value_table: Optional[FlatTable] = None
    source_ids: list[int] = Field(default_factory=list)
    insufficient_context: bool = False


# --------------------------------------------------------------------------- #
# chat response wrapper
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    """A resolved citation: a cited ``context_id`` mapped to a real source row."""
    context_id: int
    row_uid: str
    file: Optional[str] = None
    sheet: Optional[str] = None
    row: Optional[int] = None
    table_family: Optional[str] = None
    text: Optional[str] = None


class ChatResponse(BaseModel):
    """``POST /chat`` reply: the structured ``answer`` + resolved ``citations`` +
    the ``context`` it was grounded on + whether the local LLM actually ran."""
    question: str
    model: str
    device: str
    answer: ChatAnswer
    citations: list[Citation] = Field(default_factory=list)
    context: dict = Field(default_factory=dict)   # the RetrieveResponse payload
    llm_available: bool = True


# map answer_type -> the typed value field that should carry the answer
TYPE_FIELD: dict[str, str] = {
    "number": "value_number",
    "date": "value_date",
    "list": "value_list",
    "table": "value_table",
    "text": "answer_text",
}

__all__ = [
    "RetrieveReq", "ChatReq", "ChatTurn",
    "ContextIndexEntry", "RetrieveResponse",
    "TableRow", "FlatTable", "ChatAnswer",
    "Citation", "ChatResponse", "AnswerType", "TYPE_FIELD",
]
