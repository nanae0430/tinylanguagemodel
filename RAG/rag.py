"""Compatibility exports for the original RAG algorithm module.

New code should import retrieval primitives from RAG.retrieval.
This module remains available so downstream projects can keep using the
original RAG.rag import path while migrating incrementally.
"""
from RAG.retrieval.bm25 import (
    bm25,
    bm25_search,
    build_bm25_index,
    build_inverted_index,
    idf,
    tf,
    tokenize,
)
from RAG.retrieval.dense import cos_similarity
from RAG.retrieval.fusion import rrf

__all__ = [
    "bm25",
    "bm25_search",
    "build_bm25_index",
    "build_inverted_index",
    "cos_similarity",
    "idf",
    "rrf",
    "tf",
    "tokenize",
]
