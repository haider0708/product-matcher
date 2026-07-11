"""Union-find clustering over accepted edges."""

from collections import defaultdict


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        parent = self.parent.setdefault(value, value)
        while parent != value:
            self.parent[value] = self.parent.get(self.parent[value], self.parent[value])
            value = self.parent[value]
            parent = self.parent.get(value, value)
        return value

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def build_clusters(products_by_id, edges, id_prefix="c"):
    """Group products connected by edges. Returns list of cluster dicts."""
    uf = UnionFind()
    for edge in edges:
        uf.union(edge["left_id"], edge["right_id"])

    grouped: defaultdict[str, list[str]] = defaultdict(list)
    for edge in edges:
        for pid in (edge["left_id"], edge["right_id"]):
            root = uf.find(pid)
            if pid not in grouped[root]:
                grouped[root].append(pid)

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
