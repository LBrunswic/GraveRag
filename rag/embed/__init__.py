"""Embedding: row serialization + bge-m3 dense vectors + optional TabICL channel."""
from rag.embed.text_serializer import (  # noqa: F401
    serialize_record,
    load_embedder,
    embed_texts,
    free_embedder,
    EMB_DIM,
)
