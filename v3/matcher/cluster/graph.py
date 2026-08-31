"""Union-find clustering over accepted edges, respecting explicit rejections.

Union-find is transitive and rejections are not: accepting A-B and B-C merges A with C
even when A-C was explicitly judged NOT the same product. Clustering used to union every
accepted edge and never look at the negatives, although they were sitting in
pair_scores.parquet the whole time. On the 2026-08-30 run that shipped 21,443 pairs
inside a cluster that some tier had explicitly rejected -- 7,283 of them Opus `reject`
verdicts already paid for -- spread over 833 clusters holding 14,408 products (19.3% of
everything matched). Cluster c_000036 was 764 products across 32 shops, mixing Samsung
A04 through A57 under the canonical title "Galaxy A36 5G 8 Go 128 Go Noir".

So negatives are now hard constraints: a merge that would put a rejected pair in one
component is refused outright, and the refusal is counted rather than silently absorbed.
"""

from collections import defaultdict

# Terminal routes that mean "some tier decided these are NOT the same product".
#
# `llm_family` and `llm_related` belong here even though they sound positive. The prompt
# defines same_family as "same product line but a DIFFERENT variant (different capacity,
# color, RAM, bundle, size)", which is exactly a must-not-link for an exact-match cluster.
# They were left out on the theory that constraining them would fight the family clusters;
# that was simply wrong about the control flow. Family clusters are built by a separate,
# deliberately unconstrained call that is never handed this set, so nothing here can
# dissolve them. The cost of the mistake was 6,349 family pairs and 13 related pairs
# shipping inside 336 exact clusters -- a 9 kg washing machine price-compared as a 13 kg
# one, and 9,000/12,000/24,000 BTU air conditioners sold as one product. The same run
# emitted those pairs in product_families.json, so it asserted both "same product" and
# "different products in one family" about them.
REJECTING_ROUTES = frozenset(
    {
        "reranker_reject",
        "classifier_reject",
        "llm_rejected",
        "rules_reject",
        "human_reject",
        "llm_family",
        "llm_related",
    }
)


def cannot_link_from_trail(trail_rows, routes=REJECTING_ROUTES):
    """Extract must-not-link pairs from the scoring trail (the pair_scores rows)."""
    return {
        tuple(sorted([row["left_id"], row["right_id"]]))
        for row in trail_rows
        if row.get("final_route") in routes and row.get("left_id") and row.get("right_id")
    }


class ConstrainedUnionFind:
    """Union-find that refuses merges violating a must-not-link set.

    Each component carries `blocked`, the union of its members' forbidden partners, so a
    merge is checked in O(size of smaller component) rather than by rescanning edges.
    """

    def __init__(self, cannot_link=None):
        self.parent = {}
        self.members = {}
        self.blocked = {}
        self.refused = 0
        self._forbid = defaultdict(set)
        for left, right in cannot_link or ():
            self._forbid[left].add(right)
            self._forbid[right].add(left)

    def _ensure(self, pid):
        if pid not in self.parent:
            self.parent[pid] = pid
            self.members[pid] = {pid}
            self.blocked[pid] = set(self._forbid.get(pid, ()))

    def find(self, value):
        self._ensure(value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != root:
            self.parent[value], value = root, self.parent[value]
        return root

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return True
        small, large = (
            (left_root, right_root)
            if len(self.members[left_root]) <= len(self.members[right_root])
            else (right_root, left_root)
        )
        if self.members[small] & self.blocked[large]:
            self.refused += 1
            return False
        self.parent[small] = large
        self.members[large] |= self.members[small]
        self.blocked[large] |= self.blocked[small]
        del self.members[small], self.blocked[small]
        return True


# Constructed with no constraints this behaves exactly like the plain union-find it
# replaced, so callers that only want connected components keep working unchanged.
UnionFind = ConstrainedUnionFind


def build_clusters(products_by_id, edges, id_prefix="c", cannot_link=None):
    """Group products connected by edges. Returns list of cluster dicts.

    `cannot_link`: iterable of (left_id, right_id) that must never share a cluster.
    Refused merges are reported on `build_clusters.last_refused`.
    """
    uf = ConstrainedUnionFind(cannot_link)
    # Strongest edges first, so when a merge must be refused it is the weakest evidence
    # that loses. Ties break on id to keep the output reproducible run to run.
    for edge in sorted(
        edges, key=lambda e: (-float(e.get("confidence") or 0.0), e["left_id"], e["right_id"])
    ):
        uf.union(edge["left_id"], edge["right_id"])
    build_clusters.last_refused = uf.refused

    grouped: defaultdict[str, list[str]] = defaultdict(list)
    for edge in edges:
        for pid in (edge["left_id"], edge["right_id"]):
            root = uf.find(pid)
            if pid not in grouped[root]:
                grouped[root].append(pid)
    # A product whose every edge was refused is left alone in its own group. That is not a
    # cluster -- it is an unmatched product -- and shipping it as a 1-member "match" would
    # overstate coverage.
    grouped = {root: ids for root, ids in grouped.items() if len(ids) > 1}

    edge_lookup = defaultdict(list)
    for edge in edges:
        key = tuple(sorted([edge["left_id"], edge["right_id"]]))
        edge_lookup[key].append(edge)

    clusters = []
    ordered_groups = sorted(grouped.values(), key=lambda ids: sorted(ids)[0])
    for index, ids in enumerate(ordered_groups, start=1):
        ids = sorted(set(ids))
        members = defaultdict(list)
        cluster_edges = {}
        for pid in ids:
            product = products_by_id.get(pid)
            if product is None:
                continue
            members[product["shop"]].append(_member_view(product))
        for left in ids:
            for right in ids:
                if left < right and (left, right) in edge_lookup:
                    best = max(edge_lookup[(left, right)], key=lambda e: e.get("confidence", 0))
                    cluster_edges[(left, right)] = best

        confidences = [e.get("confidence", 0.0) for e in cluster_edges.values()]
        representative = _representative([products_by_id[pid] for pid in ids if pid in products_by_id])
        clusters.append(
            {
                "cluster_id": f"{id_prefix}_{index:06d}",
                "canonical_title": representative.get("title"),
                "canonical_brand": representative.get("normalized_brand") or representative.get("brand"),
                "size": sum(len(v) for v in members.values()),
                "shops": sorted(members.keys()),
                "members": dict(members),
                "min_confidence": round(min(confidences), 4) if confidences else 0.0,
                "methods": sorted({e.get("method", "rules") for e in cluster_edges.values()}),
                "conflicts": sorted({c for e in cluster_edges.values() for c in e.get("conflicts", [])}),
                "edges": [{**edge} for edge in cluster_edges.values()],
            }
        )
    return clusters


def _member_view(product):
    return {
        "id": product["id"],
        "shop": product["shop"],
        "title": product["title"],
        "url": product.get("url"),
        "brand": product.get("normalized_brand") or product.get("brand"),
        "sku": product.get("sku"),
        "price": product.get("price"),
        "stock_status": product.get("stock_status"),
    }


def _representative(products):
    if not products:
        return {}
    return max(
        products,
        key=lambda p: (
            bool(p.get("title")),
            bool(p.get("normalized_brand")),
            bool(p.get("normalized_sku")),
            len(p.get("specifications") or {}),
            len(p.get("title") or ""),
        ),
    )
