"""Unit tests for English and Chinese BM25 tokenization and ranking."""
import pytest

from RAG.retrieval.bm25 import bm25_search, build_bm25_index, tokenize


def test_english_tokenization_compatibility():
    assert tokenize("LS-DYNA and ALE-based simulations.") == [
        "ls-dyna", "and", "ale-based", "simulations"
    ]


def test_chinese_english_mixed_text_retrieval():
    pytest.importorskip("jieba")
    docs = [
        "LS-DYNA 使用 ALE 方法进行网格变形仿真。",
        "有限元模型可以分析材料的应力响应。",
        "Python 可以用于处理实验数据。",
    ]
    query = "如何在 LS-DYNA 中使用 ALE 模拟网格变形？"
    query_tokens = tokenize(query)
    doc_tokens = [tokenize(doc) for doc in docs]
    assert "ls-dyna" in query_tokens
    assert "ale" in query_tokens
    assert any(any("\u3400" <= ch <= "\u9fff" for ch in term) for term in query_tokens)
    scores = bm25_search(query_tokens, build_bm25_index(doc_tokens))
    assert max(range(len(scores)), key=scores.__getitem__) == 0
