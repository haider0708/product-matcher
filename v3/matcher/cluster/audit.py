"""Cluster sanity checks and the recall audit sweep (the "no match missed" guarantee)."""

from ..embed.ann import topk_for_queries
from ..score.rules import HARD_CONFLICTS

EMPTY: frozenset[str] = frozenset()


def sanity_check_clusters(clusters, products_by_id, cannot_link=None):
    """Flag suspicious clusters: hard conflicts inside, or way too many products per shop.

    `cannot_link` (pairs some tier explicitly rejected) is checked as a belt-and-braces
    guard. Constrained clustering should make it impossible for one to survive, so any hit
    here means the constraint was bypassed -- which is precisely how this went unnoticed
    for so long: the checks only ever looked at the edges that were *accepted*.
    """
    suspicious = []
    # Adjacency, not the raw pair set: scanning every pair inside a cluster is quadratic in
    # cluster size, and oversized clusters are exactly the ones this check exists to catch.
    forbidden: dict[str, set[str]] = {}
    for left, right in cannot_link or ():
        forbidden.setdefault(left, set()).add(right)
        forbidden.setdefault(right, set()).add(left)
    for cluster in clusters:
        reasons = []
        hard = set(cluster.get("conflicts", [])) & HARD_CONFLICTS
        if hard:
            reasons.append("hard_conflicts:" + ",".join(sorted(hard)))
        member_count = cluster.get("size", 0)
        shop_count = max(1, len(cluster.get("shops", [])))
        if member_count / shop_count > 2.0 and member_count > 6:
            reasons.append("oversized_cluster")
        if forbidden:
            ids = {m["id"] for members in cluster.get("members", {}).values() for m in members}
            # Halved: every violating pair is seen once from each endpoint.
            violations = sum(len(forbidden.get(pid, EMPTY) & ids) for pid in ids) // 2
            if violations:
                reasons.append(f"rejected_pairs_inside:{violations}")
        if reasons:
            suspicious.append({"cluster_id": cluster["cluster_id"], "reasons": reasons})
    return suspicious


def recall_sweep(
    product_ids,
    shops,
    matrix,
    matched_ids,
    judged_pairs,
    top_k=5,
    min_similarity=0.80,
    chunk=2048,
):
    """For every unmatched product, find cross-shop embedding neighbors above threshold
    that were never judged. Returns list of (left_id, right_id, similarity) to re-inject.

    This loops (in pipeline) until fixpoint: no unmatched product has an unjudged
    strong neighbor left.
    """
    if matrix.size == 0:
        return []
    id_to_index = {pid: i for i, pid in enumerate(product_ids)}
    unmatched_indices = [id_to_index[pid] for pid in product_ids if pid not in matched_ids]
    if not unmatched_indices:
        return []

    new_pairs = []
    k = min(top_k + 1, len(product_ids))
    scores, indices = topk_for_queries(matrix, unmatched_indices, k)
    for row, source_index in enumerate(unmatched_indices):
        source_id = product_ids[source_index]
        source_shop = shops[source_index]
        for score, j in zip(scores[row], indices[row]):
            j = int(j)
            if j == source_index:
                continue
            similarity = float(score)
            if similarity < min_similarity:
                break  # sorted descending
            if shops[j] == source_shop:
                continue
            left, right = sorted([source_id, product_ids[j]])
            if (left, right) in judged_pairs:
                continue
            new_pairs.append((left, right, similarity))

    # Dedupe, keep best similarity.
    best: dict[tuple[str, str], float] = {}
    for left, right, similarity in new_pairs:
        key = (left, right)
        if similarity > best.get(key, 0.0):
            best[key] = similarity
    return [(left, right, sim) for (left, right), sim in best.items()]
