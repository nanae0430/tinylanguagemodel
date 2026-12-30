"""Integration test: incremental indexing must match a full rebuild."""
from pathlib import Path

import torch
import torch.nn.functional as F

from RAG.pipeline.index_builder import append_index, build_index
from RAG.pipeline.loader import load_documents
from RAG.pipeline.storage import load_bm25_index, load_index, load_source_map


class DeterministicEmbeddingModel:
    """Small local embedding stub; avoids model downloads in the test suite."""

    def get_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts, convert_to_tensor=True, **kwargs):
        vectors = []
        for text in texts:
            vectors.append([
                float(len(text)),
                float(sum(ord(char) for char in text)),
                float(sum(ord(char) ** 2 for char in text) % 100_003),
            ])
        result = torch.tensor(vectors, dtype=torch.float32)
        return F.normalize(result, p=2, dim=-1)


def test_incremental_index_matches_full_rebuild(tmp_path: Path):
    model = DeterministicEmbeddingModel()
    source = tmp_path / "documents"
    source.mkdir()
    old_dir = tmp_path / "old_index"
    incremental_dir = tmp_path / "incremental_index"
    full_dir = tmp_path / "full_index"

    (source / "a.txt").write_text("RAG uses external knowledge.", encoding="utf-8")
    build_index(source, old_dir, model)
    (source / "b.txt").write_text(
        "Hybrid retrieval combines sparse and dense retrieval.", encoding="utf-8"
    )

    append_index(load_documents(source), old_dir, incremental_dir, model)
    build_index(source, full_dir, model)
    inc_embeddings, inc_chunks = load_index(incremental_dir)
    full_embeddings, full_chunks = load_index(full_dir)

    assert inc_chunks == full_chunks
    torch.testing.assert_close(inc_embeddings, full_embeddings, rtol=1e-4, atol=1e-5)
    assert load_bm25_index(incremental_dir) == load_bm25_index(full_dir)
    assert load_source_map(incremental_dir) == load_source_map(full_dir)
