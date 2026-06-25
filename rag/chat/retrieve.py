"""RAG-fetch: turn a free-text query into a numbered, citable retrieval payload.

``build_retrieve_payload`` wraps the existing hybrid pipeline
(``rag.retrieval.pipeline.search_with_parse``) and adds exactly what grounded chat
needs on top of ``/search``:

* a 1-based ``context_id`` on every row,
* a numbered ``context_block`` — the literal grounding text the LLM sees:
  ``[i] (file=… sheet=… row=… uid=…) <serialized row text>``,
* a ``context_index`` of location pointers (``context_id`` -> ``row_uid`` + provenance)
  so cited bracket numbers resolve to real source rows (citation-first design).

``shape_result`` is the single source of truth for the per-row API shape; it is
re-exported and reused by ``serve.model_server._shape_result`` so ``/search``,
``/retrieve`` and ``/chat`` never drift apart.
"""
from __future__ import annotations

from rag.retrieval.pipeline import search_with_parse, DEFAULT_DB


def shape_result(r: dict) -> dict:
    """Reshape a raw pipeline row into the public per-row API contract.

    Shared by ``/search`` (via ``serve._shape_result``), ``/retrieve`` and ``/chat``.
    """
    return {
        "rank": r.get("rank"),
        "row_uid": r.get("row_uid"),
        "table_family": r.get("table_family"),
        "table_id": r.get("table_id"),
        "text": r.get("text"),
        "fields": r.get("fields", {}),
        "provenance": {
            "file": r.get("file"),
            "sheet": r.get("sheet"),
            "row": r.get("row_index"),
        },
        "scores": r.get("scores", {}),
    }


def build_retrieve_payload(query: str, *, k: int = 8, use_tabicl: bool = False,
                           use_reranker: bool = True, use_llm: bool = True,
                           device: str = "cuda", db_path: str = DEFAULT_DB) -> dict:
    """Retrieve ``k`` rows and shape them into the RAG-fetch payload (a dict that
    conforms to ``schemas.RetrieveResponse``).

    Parses the query exactly once (``search_with_parse``) and returns the structured
    filters / semantic string alongside the numbered, citable rows.
    """
    results, parsed = search_with_parse(
        query, k=k, use_tabicl=use_tabicl, use_reranker=use_reranker,
        device=device, db_path=db_path, use_llm=use_llm,
    )

    shaped: list[dict] = []
    ctx_lines: list[str] = []
    ctx_index: list[dict] = []
    for i, r in enumerate(results, start=1):
        sr = shape_result(r)
        sr["context_id"] = i
        shaped.append(sr)
        prov = sr["provenance"]
        ctx_lines.append(
            f"[{i}] (file={prov['file']} sheet={prov['sheet']} "
            f"row={prov['row']} uid={sr['row_uid']}) {sr['text']}"
        )
        ctx_index.append({
            "context_id": i,
            "row_uid": sr["row_uid"],
            "file": prov["file"],
            "sheet": prov["sheet"],
            "row": prov["row"],
            "table_family": sr["table_family"],
        })

    return {
        "query": query,
        "semantic_string": parsed.semantic_string,
        "parsed_filters": [
            {"field": f.field, "op": f.op, "value": f.value, "priority": f.priority}
            for f in parsed.filters
        ],
        "results": shaped,
        "context_block": "\n".join(ctx_lines),
        "context_index": ctx_index,
    }


__all__ = ["shape_result", "build_retrieve_payload"]
