"""Dense retrieval helpers."""
import torch
import torch.nn.functional as F


def cos_similarity(query: torch.Tensor, docs: torch.Tensor, top_k: int):
    """Return top-k cosine similarities and document row indices."""
    if query.ndim != 2 or docs.ndim != 2 or query.shape[-1] != docs.shape[-1]:
        raise ValueError("Query and document embeddings must be compatible 2D tensors")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if docs.shape[0] == 0:
        raise ValueError("Cannot retrieve from an empty document matrix")
    scores = F.normalize(query, p=2, dim=-1) @ F.normalize(docs, p=2, dim=-1).T
    return torch.topk(scores, min(top_k, docs.shape[0]), dim=-1)
