"""Global nearest-neighbor search over ALL products (no blocking).

faiss is the single mandatory ANN backend: IndexHNSWFlat for the big
all-pairs kNN, exact GPU/CPU matmul for targeted query sets (recall sweep,
neighbor evidence). All vectors are L2-normalized, so inner product == cosine.
"""

import faiss
import numpy as np


def knn_pairs(product_ids, shops, matrix, top_k=15, min_similarity=0.60, progress=None):
    """Return {(left_id, right_id): similarity} for cross-shop neighbors above threshold."""
    if len(product_ids) < 2 or matrix.size == 0:
        return {}
    scores, indices = _faiss_search(matrix, top_k=top_k + 5, progress=progress)
    pairs: dict[tuple[str, str], float] = {}
    for i in range(len(product_ids)):
        kept = 0
        for score, j in zip(scores[i], indices[i]):
            j = int(j)
            if j == i or j < 0:
                continue
            if float(score) < min_similarity:
                break  # results are sorted descending
            if shops[i] == shops[j]:
                continue
            kept += 1
            if kept > top_k:
                break
            left, right = sorted([product_ids[i], product_ids[j]])
            key = (left, right)
            sim = float(score)
            if sim > pairs.get(key, 0.0):
                pairs[key] = sim
    return pairs


def _faiss_search(matrix, top_k, progress=None):
    """HNSW approximate search over the whole corpus; exact flat search for small corpora."""
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    count, dim = matrix.shape
    k = min(top_k + 1, count)

    if count < 20000:
        flat = faiss.IndexFlatIP(dim)
        flat.add(matrix)
        return flat.search(matrix, k)

    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = max(96, 4 * k)
    index.add(matrix)
    if progress:
        progress(count // 2, count)
    scores, indices = index.search(matrix, k)
    if progress:
        progress(count, count)
    return scores, indices


def cosine_topk(query_vectors, matrix, top_k=5):
    """Exact top-k cosine search of query rows against the full matrix (small query sets)."""
    query_vectors = np.ascontiguousarray(query_vectors, dtype=np.float32)
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    scores, indices = index.search(query_vectors, min(top_k + 1, len(matrix)))
    return [
        [(float(score), int(j)) for score, j in zip(scores[row], indices[row])]
        for row in range(len(query_vectors))
    ]


def topk_for_queries(matrix, query_indices, k, progress=None):
    """Exact top-k neighbors for a subset of rows against the full matrix.

    GPU chunked matmul when CUDA is available (fast on 100K+ corpora),
    otherwise memory-safe small-chunk numpy.
    Returns (scores, indices) arrays of shape (len(query_indices), k).
    """
    k = min(k, len(matrix))
    try:
        import torch

        if torch.cuda.is_available():
            return _torch_query_topk(matrix, query_indices, k, progress)
    except ImportError:
        pass
    return _numpy_query_topk(matrix, query_indices, k, progress)


def _torch_query_topk(matrix, query_indices, k, progress=None, chunk=2048):
    import torch

    device = torch.device("cuda")
    reference = torch.from_numpy(matrix).to(device)
    total = len(query_indices)
    all_scores = np.zeros((total, k), dtype=np.float32)
    all_indices = np.zeros((total, k), dtype=np.int64)
    with torch.no_grad():
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            batch = torch.from_numpy(matrix[query_indices[start:stop]]).to(device)
            sims = batch @ reference.T
            scores, indices = torch.topk(sims, k, dim=1)
            all_scores[start:stop] = scores.cpu().numpy()
            all_indices[start:stop] = indices.cpu().numpy()
            if progress:
                progress(stop, total)
    del reference
    torch.cuda.empty_cache()
    return all_scores, all_indices


def _numpy_query_topk(matrix, query_indices, k, progress=None, chunk=256):
    total = len(query_indices)
    all_scores = np.zeros((total, k), dtype=np.float32)
    all_indices = np.zeros((total, k), dtype=np.int64)
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        sims = matrix[query_indices[start:stop]] @ matrix.T
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-part, axis=1)
        all_indices[start:stop] = np.take_along_axis(idx, order, axis=1)
        all_scores[start:stop] = np.take_along_axis(part, order, axis=1)
        if progress:
            progress(stop, total)
    return all_scores, all_indices
