from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sentence_transformers import SentenceTransformer
from RAG.pipeline.index_builder import build_index, append_index
from RAG.pipeline.loader import load_documents
from RAG.pipeline.storage import (
    load_index,
    load_bm25_index,
    load_source_map,
)

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

with TemporaryDirectory() as tmp:
    root = Path(tmp)

    source = root / "documents"
    source.mkdir()

    old_dir = root / "old_index"
    incremental_dir = root / "incremental_index"
    full_dir = root / "full_index"

    # 1. 创建初始文档
    (source / "a.txt").write_text("RAG uses external knowledge.", encoding="utf-8")

    build_index(source, old_dir, model)

    # 2. 添加新文档
    (source / "b.txt").write_text(
        "Hybrid retrieval combines sparse and dense retrieval.", encoding="utf-8"
    )

    # 3. 增量构建
    append_index(load_documents(source), old_dir, incremental_dir, model)

    # 4. 全量构建
    build_index(source, full_dir, model)

    # 5. 比较结果
    inc_embeddings, inc_chunks = load_index(incremental_dir)
    full_embeddings, full_chunks = load_index(full_dir)

    assert inc_chunks == full_chunks

    torch.testing.assert_close(inc_embeddings, full_embeddings, rtol=1e-4, atol=1e-5)

    assert load_bm25_index(incremental_dir) == load_bm25_index(full_dir)

    assert load_source_map(incremental_dir) == load_source_map(full_dir)

    print("Incremental indexing test passed!")
