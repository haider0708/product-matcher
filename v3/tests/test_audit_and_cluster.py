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


# --------------------------------------------------------------- cannot-link constraints
#
# Union-find is transitive; rejection is not. Before these constraints existed, accepting
# a-b and b-c merged a with c even when a-c had been explicitly rejected -- 21,443 such
# pairs shipped in the 2026-08-30 run, 7,283 of them Opus rejections already paid for.


def _three_chain():
    return {
        p["id"]: p
        for p in [
            make_product(pid="a:1", shop="shop_a"),
            make_product(pid="b:1", shop="shop_b"),
            make_product(pid="c:1", shop="shop_c"),
        ]
    }


def test_rejected_pair_never_shares_a_cluster():
    clusters = build_clusters(
        _three_chain(),
        [edge("a:1", "b:1"), edge("b:1", "c:1")],
        cannot_link={("a:1", "c:1")},
    )
    together = [set(m["id"] for ms in c["members"].values() for m in ms) for c in clusters]
    assert not any({"a:1", "c:1"} <= group for group in together)
    assert build_clusters.last_refused == 1


def test_weakest_edge_loses_when_a_merge_must_be_refused():
    """The chain is broken at its weakest link, not wherever iteration happened to land."""
    clusters = build_clusters(
        _three_chain(),
        [edge("a:1", "b:1", confidence=0.99), edge("b:1", "c:1", confidence=0.60)],
        cannot_link={("a:1", "c:1")},
    )
    surviving = {
        frozenset(m["id"] for ms in c["members"].values() for m in ms) for c in clusters
    }
    assert frozenset({"a:1", "b:1"}) in surviving


def test_constraint_is_transitive_across_whole_components():
    """b-c must be refused because c is forbidden to a, which is already in b's component."""
    products = _three_chain() | {
        p["id"]: p for p in [make_product(pid="d:1", shop="shop_d")]
    }
    clusters = build_clusters(
        products,
        [edge("a:1", "b:1", confidence=0.99), edge("c:1", "d:1", confidence=0.98),
         edge("b:1", "c:1", confidence=0.70)],
        cannot_link={("a:1", "d:1")},
    )
    for cluster in clusters:
        ids = {m["id"] for ms in cluster["members"].values() for m in ms}
        assert not {"a:1", "d:1"} <= ids


def test_unconstrained_clustering_is_unchanged():
    """No constraints must reproduce the old plain union-find exactly."""
    products = _three_chain()
    edges = [edge("a:1", "b:1"), edge("b:1", "c:1")]
    assert len(build_clusters(products, edges, cannot_link=None)) == 1
    assert build_clusters.last_refused == 0


def test_product_orphaned_by_a_refusal_is_not_a_one_member_cluster():
    """A refused merge leaves a product matched to nothing; that is unmatched, not a cluster."""
    products = {
        p["id"]: p
        for p in [make_product(pid="a:1", shop="shop_a"), make_product(pid="b:1", shop="shop_b")]
    }
    clusters = build_clusters(products, [edge("a:1", "b:1")], cannot_link={("a:1", "b:1")})
    assert clusters == []


def test_audit_reports_a_rejected_pair_that_slipped_into_a_cluster():
    """Belt and braces: the constraint should make this impossible, so a hit means a bypass."""
    products = _three_chain()
    unconstrained = build_clusters(products, [edge("a:1", "b:1"), edge("b:1", "c:1")])
    flagged = sanity_check_clusters(unconstrained, products, cannot_link={("a:1", "c:1")})
    assert any("rejected_pairs_inside:1" in f["reasons"] for f in flagged)
    assert sanity_check_clusters(unconstrained, products, cannot_link=set()) == []


def test_cannot_link_from_trail_selects_only_rejection_routes():
    from matcher.cluster.graph import cannot_link_from_trail

    rows = [
        {"left_id": "a:1", "right_id": "b:1", "final_route": "llm_rejected"},
        {"left_id": "b:1", "right_id": "c:1", "final_route": "reranker_reject"},
        {"left_id": "c:1", "right_id": "d:1", "final_route": "llm_accepted"},
        # "Same line, different variant" is a must-not-link for an EXACT cluster. Family
        # clusters are built by a separate call that never receives this set, so
        # constraining it here cannot dissolve them.
        {"left_id": "d:1", "right_id": "e:1", "final_route": "llm_family"},
        {"left_id": "e:1", "right_id": "f:1", "final_route": "llm_related"},
        # Still undecided: the pipeline is unsure, which is not a finding either way.
        {"left_id": "f:1", "right_id": "g:1", "final_route": "review"},
    ]
    assert cannot_link_from_trail(rows) == {
        ("a:1", "b:1"),
        ("b:1", "c:1"),
        ("d:1", "e:1"),
        ("e:1", "f:1"),
    }


def test_a_family_verdict_keeps_two_variants_out_of_one_exact_cluster():
    """The 6,349-pair hole: same_family is an explicit "different product" verdict.

    Accepting A-C and B-C while judging A-B same_family used to merge all three, which is
    how a 9 kg and a 13 kg washing machine ended up sharing one cluster, one canonical
    title and one price spread.
    """
    from matcher.cluster.graph import build_clusters, cannot_link_from_trail

    products = {
        pid: {"id": pid, "shop": pid.split(":")[0], "title": pid, "price": 100.0}
        for pid in ("x:9kg", "y:13kg", "z:13kg")
    }
    edges = [
        {"left_id": "x:9kg", "right_id": "z:13kg", "confidence": 0.95, "method": "llm"},
        {"left_id": "y:13kg", "right_id": "z:13kg", "confidence": 0.99, "method": "llm"},
    ]
    trail = [{"left_id": "x:9kg", "right_id": "y:13kg", "final_route": "llm_family"}]

    merged = build_clusters(products, edges)
    assert any(len(c["members"]) == 3 for c in merged), "unconstrained: all three merge"

    split = build_clusters(products, edges, cannot_link=cannot_link_from_trail(trail))
    assert build_clusters.last_refused == 1
    # The weaker 0.95 edge is the one that loses, leaving the two 13 kg units together.
    assert [sorted(m["id"] for ms in c["members"].values() for m in ms) for c in split] == [
        ["y:13kg", "z:13kg"]
    ]
