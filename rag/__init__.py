"""TabCL RAG core — hybrid retrieval over heterogeneous financial spreadsheets.

Public surface (imported by the Sprint-6 server):
    from rag import search
    search("USD interest-rate swaps maturing in 2027 with notional over 50M",
           k=10, use_tabicl=False)
"""
from rag.retrieval.pipeline import (  # noqa: F401
    search, search_with_parse, RetrievalEngine)

__all__ = ["search", "search_with_parse", "RetrievalEngine"]
