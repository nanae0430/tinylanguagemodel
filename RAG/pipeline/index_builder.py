from .embedding import encode_chunks
from .schema import Chunk, Document
from .chunker import chunk_document
from .storage import (
    save_index,
    save_bm25_index,
    save_source_map,
    load_source_map,
    load_index,
    load_bm25_index,
)
from .loader import load_documents
from sentence_transformers import SentenceTransformer
from RAG.retrieval.bm25 import build_bm25_index, tokenize, build_inverted_index
from pathlib import Path
from .loader import load_jsonl
import torch, math


def build_index(
    source_dir: str,
    index_dir: str,
    model: SentenceTransformer,
    chunk_size: int = 500,
    overlap: int = 100,
) -> None:
    source = Path(source_dir)

    if source.is_file() and source.suffix.lower() == ".jsonl":
        documents = load_jsonl(source_dir)
    else:
        documents = load_documents(source_dir)
    source_map = {document.doc_id: document.source for document in documents}
    save_source_map(source_map, index_dir)
    chunks = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size, overlap))
    embeddings = encode_chunks(chunks, model)
    save_index(embeddings, chunks, index_dir)
    bm25_index = build_bm25_index([tokenize(chunk.text) for chunk in chunks])
    save_bm25_index(bm25_index, index_dir)


def append_index(
    documents: list[Document],
    old_index_dir: str,
    target_dir: str,
    model: SentenceTransformer,
    chunk_size: int = 500,
    overlap: int = 100,
) -> None:
    # TODO 1: 加载已有 Embeddings 和 Chunks
    embeddings, chunks = load_index(old_index_dir)
    # TODO 2: 加载已有 source_map
    source_map = load_source_map(old_index_dir)
    # TODO 3: 过滤已经建立索引的 documents
    new_documents = [doc for doc in documents if doc.doc_id not in source_map]
    # TODO 4: 仅切分新增文档
    new_chunks = []
    for document in new_documents:
        new_chunks.extend(chunk_document(document, chunk_size, overlap))
        source_map[document.doc_id] = document.source
    # TODO 5: 仅计算新增 Chunk 的 Embeddings
    new_embeddings = encode_chunks(new_chunks, model)
    # TODO 6: 拼接新旧 Embeddings 和 Chunks
    embeddings = torch.cat([embeddings, new_embeddings.cpu()], dim=0)
    chunks.extend(new_chunks)
    # TODO 7: 更新 source_map

    # TODO 8: 保存新索引
    save_source_map(source_map, target_dir)
    save_index(embeddings, chunks, target_dir)
    old_bm25_index = load_bm25_index(old_index_dir)

    new_bm25_index = append_bm25_index(
        old_bm25_index, [tokenize(chunk.text) for chunk in new_chunks]
    )

    save_bm25_index(new_bm25_index, target_dir)


def append_bm25_index(index: dict, new_docs: list[list[str]]) -> dict:
    # TODO 1: 获取旧文档数量
    num_docs = index["num_docs"]
    doc_lengths = index["doc_lengths"]
    # TODO 2: 构建新增文档的倒排索引
    new_inverted_index = build_inverted_index(new_docs)
    inverted_index = index["inverted_index"]
    # TODO 3: 将新倒排索引合并到旧索引
    for term, posting in new_inverted_index.items():
        target = inverted_index.setdefault(term, {})

        for doc_id, freq in posting.items():
            target[doc_id + num_docs] = freq
    # TODO 4: 更新 num_docs 和 doc_lengths
    num_docs += len(new_docs)
    doc_lengths += [len(doc) for doc in new_docs]
    # TODO 5: 重新计算 avgdl
    avgdl = sum(doc_lengths) / num_docs

    # TODO 6: 重新计算所有词的 IDF
    idf_scores = {
        term: math.log(
            1
            + (num_docs - len(inverted_index.get(term, {})) + 0.5)
            / (len(inverted_index.get(term, {})) + 0.5)
        )
        for term in inverted_index
    }

    return {
        "inverted_index": inverted_index,
        "num_docs": num_docs,
        "doc_lengths": doc_lengths,
        "avgdl": avgdl,
        "idf_scores": idf_scores,
    }
