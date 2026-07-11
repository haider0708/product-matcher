"""Clustering, sanity audit, and recall sweep behavior."""

import numpy as np
from conftest import make_product

from matcher.cluster.audit import recall_sweep, sanity_check_clusters
from matcher.cluster.graph import build_clusters


def edge(left, right, confidence=0.95, method="rules", conflicts=None):
    return {
        "left_id": left,
        "right_id": right,
        "confidence": confidence,
        "method": method,
        "conflicts": conflicts or [],
        "sources": ["test"],
    }


def test_union_find_transitive_cluster():
    products = {
        p["id"]: p
        for p in [
            make_product(pid="a:1", shop="shop_a"),
            make_product(pid="b:1", shop="shop_b"),
            make_product(pid="c:1", shop="shop_c"),
        ]
    }
    clusters = build_clusters(products, [edge("a:1", "b:1"), edge("b:1", "c:1")])
    assert len(clusters) == 1
    assert clusters[0]["size"] == 3
    assert set(clusters[0]["shops"]) == {"shop_a", "shop_b", "shop_c"}


def test_sanity_flags_oversized_and_conflicted():
    products = {}
    edges = []
    for index in range(8):
        pid = f"shop_a:{index}" if index % 2 == 0 else f"shop_b:{index}"
        products[pid] = make_product(pid=pid, shop=pid.split(":")[0])
        if index:
            previous = f"shop_a:{index - 1}" if (index - 1) % 2 == 0 else f"shop_b:{index - 1}"
            edges.append(edge(previous, pid, conflicts=["gpu_conflict"] if index == 3 else []))
    clusters = build_clusters(products, edges)
    flagged = sanity_check_clusters(clusters, products)
    assert flagged
    reasons = flagged[0]["reasons"]
    assert any("hard_conflicts" in reason for reason in reasons)
    assert "oversized_cluster" in reasons


def test_recall_sweep_finds_unjudged_strong_neighbor():
    product_ids = ["a:1", "b:1", "c:1"]
    shops = ["shop_a", "shop_b", "shop_c"]
    vec = np.array([1.0, 0.0], dtype=np.float32)
    similar = np.array([0.99, 0.14], dtype=np.float32)
    similar /= np.linalg.norm(similar)
    different = np.array([0.0, 1.0], dtype=np.float32)
    matrix = np.vstack([vec, similar, different])

    pairs = recall_sweep(
        product_ids,
        shops,
        matrix,
        matched_ids=set(),
        judged_pairs=set(),
        top_k=2,
        min_similarity=0.8,
    )
    assert ("a:1", "b:1") in {(left, right) for left, right, _ in pairs}
    assert all({left, right} != {"a:1", "c:1"} for left, right, _ in pairs)


def test_recall_sweep_skips_judged_and_matched():
    product_ids = ["a:1", "b:1"]
    shops = ["shop_a", "shop_b"]
    matrix = np.vstack([[1.0, 0.0], [1.0, 0.0]]).astype(np.float32)

    assert recall_sweep(product_ids, shops, matrix, set(), {("a:1", "b:1")}, min_similarity=0.8) == []
    assert recall_sweep(product_ids, shops, matrix, {"a:1", "b:1"}, set(), min_similarity=0.8) == []
