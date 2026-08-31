"""Global nearest-neighbor search over ALL products (no blocking).

faiss is the single mandatory ANN backend: IndexHNSWFlat for the big
all-pairs kNN, exact GPU/CPU matmul for targeted query sets (recall sweep,
neighbor evidence). All vectors are L2-normalized, so inner product == cosine.
"""

import faiss
import numpy as np


# How much deeper than top_k to search, so that discarding same-shop neighbors still
# leaves top_k cross-shop ones. The old code searched top_k+5 and filtered afterwards,
# which quietly starved exactly the products that need retrieval most: a shop listing 40
# variants of one phone fills all 20 returned slots with its own inventory, and that
# product generates ZERO cross-shop candidates. It is then reported as "unmatched", which
# reads as "no match exists" rather than "never asked". Measured on the 2026-08-30 run:
# 150,077 cross-shop pairs at cosine >= 0.80 sat within the exact top-15 and had never
# been scored.
DEPTH_MULTIPLIER = 6

# Above this corpus size, exact search stops being worth the wall clock and HNSW takes
# over. 159,505 products x 1024 dims runs in ~20 min on 8 CPU cores, against a pipeline
# measured in hours -- cheap for removing a whole class of silent recall loss.
EXACT_SEARCH_MAX_PRODUCTS = 400_000


def knn_pairs(product_ids, shops, matrix, top_k=15, min_similarity=0.60, progress=None):
    """Return {(left_id, right_id): similarity} for cross-shop neighbors above threshold.

    Retrieves DEPTH_MULTIPLIER x top_k neighbors and keeps the first top_k that are
    cross-shop, so same-shop near-duplicates cannot consume the budget.
    """
    if len(product_ids) < 2 or matrix.size == 0:
        return {}
    search_k = min(len(product_ids), top_k * DEPTH_MULTIPLIER + 10)
    scores, indices = _faiss_search(matrix, top_k=search_k, progress=progress)
    pairs: dict[tuple[str, str], float] = {}
    # A product is "starved" when the search ran out of depth while still above the
    # similarity floor and still short of top_k cross-shop neighbors -- i.e. the depth
    # limit, not the data, decided its candidate list. Returned so the caller can say how
    # much retrieval it truncated instead of silently under-generating.
    starved = 0
    for i in range(len(product_ids)):
        kept = 0
        exhausted = True
        for score, j in zip(scores[i], indices[i]):
            j = int(j)
            if j == i or j < 0:
                continue
            if float(score) < min_similarity:
                exhausted = False  # stopped on similarity, which is the intended stop
                break
            if shops[i] == shops[j]:
                continue
            kept += 1
            if kept > top_k:
                exhausted = False  # stopped on top_k, also intended
                break
            left, right = sorted([product_ids[i], product_ids[j]])
            key = (left, right)
            sim = float(score)
            if sim > pairs.get(key, 0.0):
                pairs[key] = sim
        if exhausted and kept <= top_k:
            starved += 1
    knn_pairs.last_starved = starved
    knn_pairs.last_search_k = search_k
    return pairs


def _faiss_search(matrix, top_k, progress=None):
    """Exact search where affordable, HNSW above EXACT_SEARCH_MAX_PRODUCTS.

    HNSW is approximate, and its misses are invisible: nothing downstream can tell the
    difference between "this product has no cross-shop neighbor" and "the graph walk did
    not reach it". Recall here bounds the recall of the entire pipeline -- no later stage
    can match a pair that was never retrieved -- so it is the wrong place to trade
    accuracy for speed at this corpus size.
    """
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    count, dim = matrix.shape
    k = min(top_k + 1, count)

    if count <= EXACT_SEARCH_MAX_PRODUCTS:
        return topk_for_queries(matrix, list(range(count)), k, progress=progress)

    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    # efSearch must exceed k by a wide margin or HNSW returns a badly truncated list;
    # the previous 4x floor was tuned for k=20 and degrades as depth grows.
    index.hnsw.efSearch = max(256, 6 * k)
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
