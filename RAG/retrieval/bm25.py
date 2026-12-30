"""Sparse retrieval primitives: tokenization, inverted index, and BM25 scoring."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict


def tokenize(text: str) -> list[str]:
    """Tokenize English and Chinese text for BM25.

    English technical terms such as LS-DYNA and ALE-based are preserved.
    Chinese spans are segmented with jieba so indexing and querying share the
    same token boundaries.
    """
    parts = re.findall(
        r"[a-z0-9]+(?:-[a-z0-9]+)*|[\u3400-\u9fff]+",
        text.lower(),
    )
    if not any("\u3400" <= part[0] <= "\u9fff" for part in parts):
        return parts

    try:
        import jieba
    except ImportError as exc:
        raise ImportError(
            "Chinese BM25 tokenization requires jieba. "
            "Install it with: python -m pip install jieba"
        ) from exc

    tokens: list[str] = []
    for part in parts:
        if "\u3400" <= part[0] <= "\u9fff":
            tokens.extend(word for word in jieba.lcut(part, HMM=False) if word.strip())
        else:
            tokens.append(part)
    return tokens


def build_inverted_index(docs: list[list[str]]) -> dict[str, dict[int, int]]:
    """Build a term -> document index -> term-frequency mapping."""
    index: dict[str, dict[int, int]] = defaultdict(dict)
    for doc_index, tokens in enumerate(docs):
        for term, frequency in Counter(tokens).items():
            index[term][doc_index] = frequency
    return dict(index)


def build_bm25_index(docs: list[list[str]]) -> dict:
    """Build the serializable statistics required for BM25 search."""
    inverted_index = build_inverted_index(docs)
    num_docs = len(docs)
    doc_lengths = [len(doc) for doc in docs]
    avgdl = sum(doc_lengths) / num_docs if num_docs else 0.0
    idf_scores = {
        term: math.log(1 + (num_docs - len(posting) + 0.5) / (len(posting) + 0.5))
        for term, posting in inverted_index.items()
    }
    return {
        "inverted_index": inverted_index,
        "num_docs": num_docs,
        "doc_lengths": doc_lengths,
        "avgdl": avgdl,
        "idf_scores": idf_scores,
    }


def tf(term_tf: int, doc_len: int, avgdl: float, k1: float = 1.5, b: float = 0.75) -> float:
    """BM25 term-frequency saturation and document-length normalization."""
    if term_tf <= 0 or avgdl <= 0:
        return 0.0
    return term_tf * (k1 + 1) / (
        term_tf + k1 * (1 - b + b * doc_len / avgdl)
    )


def bm25_search(query: list[str], index: dict, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Return one BM25 score per indexed document."""
    scores = [0.0] * index["num_docs"]
    for term in query:
        posting = index["inverted_index"].get(term, {})
        idf_score = index["idf_scores"].get(term)
        if idf_score is None:
            continue
        for doc_index, frequency in posting.items():
            score = tf(
                frequency,
                index["doc_lengths"][doc_index],
                index["avgdl"],
                k1,
                b,
            )
            scores[doc_index] += score * idf_score
    return scores


def idf(term: str, docs: list[list[str]]) -> float:
    """Calculate the BM25 inverse-document-frequency component."""
    document_frequency = sum(term in tokens for tokens in docs)
    return math.log(
        1 + (len(docs) - document_frequency + 0.5) / (document_frequency + 0.5)
    )


def bm25(query: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Convenience BM25 scorer for an in-memory list of tokenized documents."""
    if not docs:
        return []
    avgdl = sum(len(tokens) for tokens in docs) / len(docs)
    idf_scores = {term: idf(term, docs) for term in set(query)}
    return [
        sum(
            idf_scores[term] * tf(tokens.count(term), len(tokens), avgdl, k1, b)
            for term in query
        )
        for tokens in docs
    ]
