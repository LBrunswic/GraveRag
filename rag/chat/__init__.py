"""Grounded local-LLM chat over retrieved spreadsheet rows.

Public surface (imported by ``serve.model_server`` for ``POST /retrieve`` + ``POST /chat``):

    from rag.chat.retrieve import build_retrieve_payload, shape_result
    from rag.chat.generate import generate_answer
    from rag.chat.schemas import RetrieveReq, ChatReq, ChatAnswer, ChatResponse

The chatbot **extracts verbatim and never computes** (no aggregates this phase); it
cites retrieved rows by their 1-based bracket index, and those indices are clamped +
resolved to ``row_uid`` so fabricated citations are impossible.
"""
from rag.chat.retrieve import build_retrieve_payload, shape_result  # noqa: F401
from rag.chat.generate import generate_answer  # noqa: F401
from rag.chat.agent import agentic_answer  # noqa: F401
from rag.chat.schemas import (  # noqa: F401
    RetrieveReq, ChatReq, ChatAnswer, ChatResponse, RetrieveResponse, Citation,
)

__all__ = [
    "build_retrieve_payload", "shape_result", "generate_answer", "agentic_answer",
    "RetrieveReq", "ChatReq", "ChatAnswer", "ChatResponse",
    "RetrieveResponse", "Citation",
]
