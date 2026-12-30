"""Rank-fusion algorithms used by retrieval experiments."""
import torch


def rrf(
    bm25_indices: torch.Tensor,
    dense_indices: torch.Tensor,
    bm25_values: torch.Tensor,
    num_docs: int,
    c: int = 60,
) -> torch.Tensor:
    """Fuse BM25 and dense rankings using Reciprocal Rank Fusion."""
    if bm25_indices.ndim != 2 or dense_indices.ndim != 2:
        raise ValueError("Rankings must be 2D tensors")
    if bm25_indices.shape[0] != dense_indices.shape[0]:
        raise ValueError("BM25 and dense rankings must have the same batch size")
    if bm25_indices.shape != bm25_values.shape:
        raise ValueError("BM25 indices and scores must have the same shape")
    batch_size, rank_count = bm25_indices.shape
    scores = torch.zeros(
        (batch_size, num_docs),
        device=bm25_indices.device,
        dtype=torch.float32,
    )
    ranks = torch.arange(1, rank_count + 1, device=bm25_indices.device)
    weights = 1.0 / (c + ranks)
    valid_bm25 = bm25_values > 0
    scores.scatter_add_(-1, bm25_indices, valid_bm25.float() * weights[None, :])
    dense_rank_count = dense_indices.shape[1]
    dense_ranks = torch.arange(1, dense_rank_count + 1, device=dense_indices.device)
    dense_weights = 1.0 / (c + dense_ranks)
    scores.scatter_add_(
        -1,
        dense_indices,
        dense_weights[None, :].expand(batch_size, -1),
    )
    return scores
