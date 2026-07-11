import itertools
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .normalization import (
    BUNDLE_MARKERS,
    extract_attributes,
    normalize_brand,
    normalize_sku,
    normalize_text,
    normalize_title,
    product_text,
    title_tokens,
)
from .state import pair_key_from_products, product_key


SHOP_ORDER = ["mytek", "spacenet", "tunisianet"]
HARD_REJECT_CONFLICTS = {
    "brand_conflict",
    "gpu_board_conflict",
    "gpu_conflict",
    "model_conflict",
    "network_conflict",
    "screen_size_conflict",
    "size_marker_conflict",
    "tier_conflict",
}
SAME_SKU_REVIEW_CONFLICTS = HARD_REJECT_CONFLICTS | {
    "bundle_marker",
    "color_conflict",
    "ram_gb_conflict",
    "storage_gb_conflict",
}


@dataclass
class PairScore:
    decision: str
    confidence: float
    method: str
    evidence: dict = field(default_factory=dict)
    conflicts: list = field(default_factory=list)
    relationship_type: str = None

    def __post_init__(self):
        if self.relationship_type:
            return
        if self.decision == "match":
            self.relationship_type = "exact_match"
        elif self.decision == "reject":
            self.relationship_type = "reject"
        else:
            self.relationship_type = "review"


def jaccard(left, right):
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def cosine_from_counters(left, right):
    if not left or not right:
        return 0.0
    common = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def char_ngrams(text, size=3):
    compact = normalize_title(text).replace(" ", "")
    if len(compact) <= size:
        return {compact} if compact else set()
    return {compact[index : index + size] for index in range(len(compact) - size + 1)}


def text_similarity(left, right):
    left_tokens = title_tokens(left)
    right_tokens = title_tokens(right)
    token_score = jaccard(left_tokens, right_tokens)
    char_score = jaccard(char_ngrams(left), char_ngrams(right))
    return max(token_score, (token_score * 0.65) + (char_score * 0.35))


def model_conflict(left_attrs, right_attrs):
    left_models = set(left_attrs["model_tokens"])
    right_models = set(right_attrs["model_tokens"])
    if not left_models or not right_models:
        return False

    if variant_token_conflict(left_models, right_models):
        return True

    shared = left_models & right_models
    if distinctive_token_conflict(left_models, right_models, shared):
        return True

    if shared:
        return False

    def strong(tokens):
        return {
            token
            for token in tokens
            if any(char.isalpha() for char in token)
            and any(char.isdigit() for char in token)
            and len(token) >= 3
        }

    return bool(strong(left_models) and strong(right_models))


def distinctive_token_conflict(left_models, right_models, shared):
    left_distinctive = distinctive_tokens(left_models - shared)
    right_distinctive = distinctive_tokens(right_models - shared)
    if not left_distinctive or not right_distinctive:
        return False
    return left_distinctive.isdisjoint(right_distinctive)


def distinctive_tokens(tokens):
    return {
        token
        for token in tokens
        if len(token) >= 4
        and any(char.isalpha() for char in token)
        and any(char.isdigit() for char in token)
    }


def variant_token_conflict(left_models, right_models):
    left_variants = variant_tokens(left_models)
    right_variants = variant_tokens(right_models)
    for prefix, left_values in left_variants.items():
        right_values = right_variants.get(prefix)
        if not right_values:
            continue
        if left_values.isdisjoint(right_values):
            return True
    return False


def variant_tokens(tokens):
    variants = defaultdict(set)
    for token in tokens:
        match = None
        for pattern in [r"^([a-z]{1,5})(\d{1,5})[a-z]*$", r"^\d{1,3}([a-z]{1,5})(\d{1,5})[a-z]*$"]:
            match = re.match(pattern, token)
            if match:
                break
        if match:
            prefix, number = match.group(1), match.group(2)
            if prefix not in {"g", "go", "gb", "to", "tb"}:
                variants[prefix].add(number)
    return variants


def attribute_compatibility(left_attrs, right_attrs):
    conflicts = []
    matches = []

    if model_conflict(left_attrs, right_attrs):
        conflicts.append("model_conflict")
    elif set(left_attrs["model_tokens"]) & set(right_attrs["model_tokens"]):
        matches.append("model_token")

    for key in ["ram_gb", "storage_gb"]:
        left_value = left_attrs.get(key)
        right_value = right_attrs.get(key)
        if left_value and right_value:
            if left_value == right_value:
                matches.append(key)
            else:
                conflicts.append(f"{key}_conflict")

    for key in ["gpu", "network"]:
        left_value = left_attrs.get(key)
        right_value = right_attrs.get(key)
        if left_value and right_value:
            if left_value == right_value:
                matches.append(key)
            else:
                conflicts.append(f"{key}_conflict")

    left_gpu_board = set(left_attrs.get("gpu_board") or [])
    right_gpu_board = set(right_attrs.get("gpu_board") or [])
    if left_attrs.get("gpu") and right_attrs.get("gpu") and left_gpu_board and right_gpu_board:
        if left_gpu_board & right_gpu_board:
            matches.append("gpu_board")
        else:
            conflicts.append("gpu_board_conflict")

    if left_attrs.get("screen_size") and right_attrs.get("screen_size"):
        if abs(left_attrs["screen_size"] - right_attrs["screen_size"]) <= 0.2:
            matches.append("screen_size")
        else:
            conflicts.append("screen_size_conflict")

    if left_attrs.get("size_marker") and right_attrs.get("size_marker"):
        if left_attrs["size_marker"] == right_attrs["size_marker"]:
            matches.append("size_marker")
        else:
            conflicts.append("size_marker_conflict")

    if left_attrs.get("color") and right_attrs.get("color"):
        if left_attrs["color"] == right_attrs["color"]:
            matches.append("color")
        else:
            conflicts.append("color_conflict")

    left_tiers = set(left_attrs.get("tiers") or [])
    right_tiers = set(right_attrs.get("tiers") or [])
    if left_tiers != right_tiers and (left_tiers or right_tiers):
        conflicts.append("tier_conflict")
    elif left_tiers and right_tiers:
        matches.append("tier")

    if left_attrs.get("bundle") != right_attrs.get("bundle"):
        conflicts.append("bundle_marker")

    return matches, conflicts


def price_similarity(left_price, right_price):
    if left_price is None or right_price is None:
        return 0.5
    try:
        left_value = float(left_price)
        right_value = float(right_price)
    except (TypeError, ValueError):
        return 0.5
    if left_value <= 0 or right_value <= 0:
        return 0.5
    ratio = abs(left_value - right_value) / max(left_value, right_value)
    return max(0.0, 1.0 - min(ratio, 1.0))


def score_pair(left, right, category_compatible=False, embedding_similarity=None):
    left_sku = normalize_sku(left.get("sku"))
    right_sku = normalize_sku(right.get("sku"))
    left_brand = normalize_brand(left.get("brand"))
    right_brand = normalize_brand(right.get("brand"))
    left_title = normalize_title(left.get("title"))
    right_title = normalize_title(right.get("title"))
    left_attrs = extract_attributes(left.get("title"), left.get("specifications"))
    right_attrs = extract_attributes(right.get("title"), right.get("specifications"))

    evidence = {
        "left_sku": left_sku,
        "right_sku": right_sku,
        "left_brand": left_brand,
        "right_brand": right_brand,
        "category_compatible": category_compatible,
    }

    brand_conflict = bool(left_brand and right_brand and left_brand != right_brand)
    attr_matches, conflicts = attribute_compatibility(left_attrs, right_attrs)
    if brand_conflict:
        conflicts.append("brand_conflict")
    if left_sku and right_sku and left_sku != right_sku:
        conflicts.append("sku_mismatch")

    if left_sku and right_sku and left_sku == right_sku and not brand_conflict:
        confidence = 0.99
        if SAME_SKU_REVIEW_CONFLICTS & set(conflicts):
            return PairScore("review", 0.88, "sku", {**evidence, "attribute_matches": attr_matches}, conflicts, "same_family")
        return PairScore("match", confidence, "sku", {**evidence, "attribute_matches": attr_matches}, conflicts)

    if HARD_REJECT_CONFLICTS & set(conflicts):
        return PairScore("reject", 0.0, "rules", evidence, conflicts)

    title_score = text_similarity(left.get("title"), right.get("title"))
    price_score = price_similarity(left.get("price"), right.get("price"))
    sku_score = jaccard([left_sku], [right_sku]) if left_sku and right_sku else 0.0
    category_score = 1.0 if category_compatible else 0.0
    attr_score = min(1.0, len(attr_matches) / 3.0)
    embedding_score = embedding_similarity if embedding_similarity is not None else title_score
    same_brand = bool(left_brand and right_brand and left_brand == right_brand)

    same_title_tokens = set(title_tokens(left.get("title"))) == set(title_tokens(right.get("title")))
    if same_title_tokens and left_brand and left_brand == right_brand and category_compatible:
        confidence = 0.94 if not conflicts else 0.84
        decision = "match" if confidence >= 0.92 else "review"
        return PairScore(
            decision,
            confidence,
            "exact_title",
            {**evidence, "title_similarity": title_score, "attribute_matches": attr_matches},
            conflicts,
            "exact_match" if decision == "match" else "same_family",
        )

    confidence = (
        0.34 * title_score
        + 0.18 * embedding_score
        + 0.18 * attr_score
        + 0.12 * price_score
        + 0.1 * category_score
        + 0.08 * sku_score
    )

    if (
        same_brand
        and category_compatible
        and len(attr_matches) >= 3
        and title_score >= 0.68
        and not conflicts
    ):
        return PairScore(
            "match",
            max(0.93, round(confidence, 4)),
            "rules",
            {**evidence, "title_similarity": title_score, "attribute_matches": attr_matches},
            conflicts,
        )

    if (
        same_brand
        and category_compatible
        and title_score >= 0.58
        and any(conflict.endswith("_conflict") for conflict in conflicts)
    ):
        return PairScore(
            "review",
            max(0.76, round(confidence, 4)),
            "rules",
            {**evidence, "title_similarity": title_score, "attribute_matches": attr_matches},
            conflicts,
            "same_family",
        )

    if "bundle_marker" in conflicts and confidence >= 0.65:
        return PairScore(
            "review",
            min(max(confidence, 0.76), 0.89),
            "rules",
            {**evidence, "title_similarity": title_score, "attribute_matches": attr_matches},
            conflicts,
            "same_family",
        )

    if "sku_mismatch" in conflicts and confidence >= 0.75:
        return PairScore(
            "review",
            min(max(confidence, 0.76), 0.89),
            "rules",
            {**evidence, "title_similarity": title_score, "attribute_matches": attr_matches},
            conflicts,
            "same_family",
        )

    if confidence >= 0.92:
        decision = "match"
    elif confidence >= 0.75:
        decision = "review"
    else:
        decision = "reject"

    return PairScore(
        decision,
        round(confidence, 4),
        "rules",
        {
            **evidence,
            "title_similarity": round(title_score, 4),
            "embedding_similarity": round(embedding_score, 4),
            "price_similarity": round(price_score, 4),
            "attribute_matches": attr_matches,
        },
        conflicts,
        "exact_match" if decision == "match" else decision,
    )


class UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def build_clusters(products_by_id, edges):
    matched_ids = set()
    for edge in edges:
        matched_ids.add(edge["left_id"])
        matched_ids.add(edge["right_id"])

    uf = UnionFind(matched_ids)
    for edge in edges:
        uf.union(edge["left_id"], edge["right_id"])

    grouped = defaultdict(list)
    for product_id in matched_ids:
        grouped[uf.find(product_id)].append(product_id)

    edge_lookup = defaultdict(list)
    for edge in edges:
        edge_lookup[edge["left_id"]].append(edge)
        edge_lookup[edge["right_id"]].append(edge)

    clusters = []
    for index, ids in enumerate(sorted(grouped.values(), key=lambda values: sorted(values)[0]), start=1):
        members = {shop: [] for shop in SHOP_ORDER}
        cluster_edges = []
        for product_id in sorted(ids):
            product = products_by_id[product_id]
            members.setdefault(product.get("shop"), []).append(slim_product(product_id, product))
            cluster_edges.extend(edge_lookup[product_id])

        unique_edges = {
            tuple(sorted([edge["left_id"], edge["right_id"]])): edge for edge in cluster_edges
        }.values()
        confidences = [edge.get("confidence", 0.0) for edge in unique_edges]
        methods = [edge.get("method", "rules") for edge in unique_edges]
        representative = choose_representative([products_by_id[product_id] for product_id in ids])

        clusters.append(
            {
                "cluster_id": f"cluster_{index:06d}",
                "canonical_title": representative.get("title"),
                "canonical_brand": representative.get("brand"),
                "canonical_top_category": representative.get("top_category"),
                "members": {shop: values for shop, values in members.items() if values},
                "confidence": round(min(confidences) if confidences else 0.0, 4),
                "match_method": choose_method(methods),
                "evidence": list(unique_edges),
                "conflicts": sorted(
                    {
                        conflict
                        for edge in unique_edges
                        for conflict in edge.get("conflicts", [])
                    }
                ),
            }
        )

    return clusters


def build_families(products_by_id, edges):
    families = build_clusters(products_by_id, edges)
    for family in families:
        family["family_id"] = family.pop("cluster_id").replace("cluster", "family")
        family["relationship_type"] = "same_family"
    return families


def choose_method(methods):
    priority = ["manual", "embedding_ai", "sku", "exact_title", "rules"]
    for method in priority:
        if method in methods:
            return method
    return methods[0] if methods else "rules"


def choose_representative(products):
    return max(
        products,
        key=lambda product: (
            bool(product.get("title")),
            bool(product.get("brand")),
            bool(product.get("sku")),
            len(product.get("specifications") or {}),
            -SHOP_ORDER.index(product.get("shop")) if product.get("shop") in SHOP_ORDER else -99,
        ),
    )


def slim_product(product_id, product):
    return {
        "id": product_id,
        "url": product.get("url"),
        "title": product.get("title"),
        "sku": product.get("sku"),
        "brand": product.get("brand"),
        "price": product.get("price"),
        "top_category": product.get("top_category"),
        "low_category": product.get("low_category"),
        "subcategory": product.get("subcategory"),
    }


class ProductMatcher:
    def __init__(
        self,
        category_groups,
        auto_threshold=0.92,
        review_threshold=0.75,
        max_bucket_size=250,
        ai_judge=None,
        max_candidate_pairs=750000,
        labels=None,
        extra_candidate_pairs=None,
    ):
        self.category_groups = category_groups
        self.auto_threshold = auto_threshold
        self.review_threshold = review_threshold
        self.max_bucket_size = max_bucket_size
        self.ai_judge = ai_judge
        self.max_candidate_pairs = max_candidate_pairs
        self.labels = labels or {}
        self.extra_candidate_pairs = set(extra_candidate_pairs or [])
        self.category_lookup = self._build_category_lookup(category_groups)

    def _build_category_lookup(self, groups):
        lookup = {}
        for group in groups:
            canonical = group["canonical"]
            for shop in SHOP_ORDER:
                for category in group.get(shop, []):
                    lookup[(shop, normalize_text(category))] = canonical
        return lookup

    def canonical_category(self, shop, category):
        return self.category_lookup.get((shop, normalize_text(category)), normalize_text(category))

    def match(self, products_by_shop):
        products_by_id = {}
        prepared = []
        for shop in SHOP_ORDER:
            for index, product in enumerate(products_by_shop.get(shop, [])):
                if product.get("error") or not product.get("title"):
                    continue
                product = dict(product)
                product_id = f"{shop}:{index}"
                product["id"] = product_id
                product["canonical_category"] = self.canonical_category(shop, product.get("top_category"))
                product["normalized_sku"] = normalize_sku(product.get("sku"))
                product["normalized_brand"] = normalize_brand(product.get("brand"))
                product["normalized_title"] = normalize_title(product.get("title"))
                product["title_tokens"] = set(title_tokens(product.get("title")))
                products_by_id[product_id] = product
                prepared.append(product)

        accepted_edges = []
        family_edges = []
        review_items = []
        seen_pairs = set()
        token_frequency = self._token_frequency(prepared)
        labels_applied = self._apply_labels(products_by_id, accepted_edges, family_edges)

        for left_id, right_id in self.generate_candidate_pairs(prepared, token_frequency):
            key = tuple(sorted([left_id, right_id]))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            if len(seen_pairs) > self.max_candidate_pairs:
                break
            left = products_by_id[left_id]
            right = products_by_id[right_id]
            label = self.labels.get(pair_key_from_products(left, right))
            if label and label.get("decision") == "reject":
                labels_applied += 1
                continue
            if label and label.get("decision") == "accept_exact":
                edge = self._manual_edge(left_id, right_id, left, right, label, "exact_match")
                accepted_edges.append(edge)
                family_edges.append(edge)
                labels_applied += 1
                continue
            if label and label.get("decision") == "same_family":
                family_edges.append(self._manual_edge(left_id, right_id, left, right, label, "same_family"))
                labels_applied += 1
                continue
            category_compatible = left["canonical_category"] == right["canonical_category"]
            pair = score_pair(left, right, category_compatible=category_compatible)
            edge = self._edge(left_id, right_id, pair, left, right)
            if pair.decision == "match" and pair.confidence >= self.auto_threshold:
                accepted_edges.append(edge)
                family_edges.append(edge)
            elif pair.decision == "review" and pair.confidence >= self.review_threshold:
                judged_edge = self._maybe_judge(edge, left, right)
                if judged_edge["decision"] == "match" and judged_edge["confidence"] >= self.auto_threshold:
                    accepted_edges.append(judged_edge)
                    family_edges.append(judged_edge)
                else:
                    review_items.append(judged_edge)
                    if judged_edge.get("relationship_type") == "same_family":
                        family_edges.append(judged_edge)

        clusters = build_clusters(products_by_id, accepted_edges)
        families = build_families(products_by_id, family_edges)
        return {
            "clusters": clusters,
            "families": families,
            "manual_review": sorted(review_items, key=lambda item: item["confidence"], reverse=True),
            "accepted_edges": accepted_edges,
            "family_edges": family_edges,
            "products_by_id": products_by_id,
            "summary": {
                "products_loaded": len(prepared),
                "candidate_pairs": len(seen_pairs),
                "accepted_edges": len(accepted_edges),
                "review_edges": len(review_items),
                "clusters": len(clusters),
                "family_clusters": len(families),
                "labels_applied": labels_applied,
                "candidate_pair_limit_reached": len(seen_pairs) > self.max_candidate_pairs,
            },
        }

    def _maybe_judge(self, edge, left, right):
        if not self.ai_judge:
            return edge
        judgement = self.ai_judge.judge(left, right, edge)
        if not judgement:
            return edge
        edge = dict(edge)
        edge["decision"] = judgement.get("decision", edge["decision"])
        edge["confidence"] = float(judgement.get("confidence", edge["confidence"]))
        edge["method"] = judgement.get("method", "embedding_ai")
        edge["ai_judgement"] = judgement
        edge["conflicts"] = sorted(set(edge.get("conflicts", []) + judgement.get("conflicts", [])))
        return edge

    def generate_candidate_pairs(self, products, token_frequency=None):
        indexes = defaultdict(list)
        for product in products:
            for key in self.blocking_keys(product, token_frequency or {}):
                indexes[key].append(product["id"])

        for ids in indexes.values():
            if len(ids) < 2 or len(ids) > self.max_bucket_size:
                continue
            for left_id, right_id in itertools.combinations(sorted(set(ids)), 2):
                if left_id.split(":", 1)[0] != right_id.split(":", 1)[0]:
                    yield left_id, right_id
        for left_id, right_id in sorted(self.extra_candidate_pairs):
            if left_id.split(":", 1)[0] != right_id.split(":", 1)[0]:
                yield left_id, right_id

    def blocking_keys(self, product, token_frequency=None):
        keys = []
        category = product["canonical_category"]
        brand = product["normalized_brand"] or "unknown"
        sku = product["normalized_sku"]
        if sku:
            keys.append(("sku", sku))
        if product["normalized_title"]:
            keys.append(("title", category, brand, product["normalized_title"]))

        attrs = extract_attributes(product.get("title"), product.get("specifications"))
        for model in attrs["model_tokens"][:5]:
            keys.append(("model", category, brand, model))

        token_frequency = token_frequency or {}
        tokens = [
            token
            for token in sorted(product["title_tokens"])
            if token not in BUNDLE_MARKERS
            and token_frequency.get((category, brand, token), 999999) <= self.max_bucket_size
        ]
        for token in tokens[:4]:
            if any(char.isdigit() for char in token) or len(token) >= 6:
                keys.append(("token", category, brand, token))
        return keys

    def _token_frequency(self, products):
        counts = Counter()
        for product in products:
            category = product["canonical_category"]
            brand = product["normalized_brand"] or "unknown"
            for token in product["title_tokens"]:
                if token not in BUNDLE_MARKERS:
                    counts[(category, brand, token)] += 1
        return counts

    def _edge(self, left_id, right_id, pair, left, right):
        return {
            "left_id": left_id,
            "right_id": right_id,
            "left_shop": left.get("shop"),
            "right_shop": right.get("shop"),
            "decision": pair.decision,
            "confidence": pair.confidence,
            "method": pair.method,
            "relationship_type": pair.relationship_type,
            "evidence": pair.evidence,
            "conflicts": pair.conflicts,
            "left_product": slim_product(left_id, left),
            "right_product": slim_product(right_id, right),
        }

    def _manual_edge(self, left_id, right_id, left, right, label, relationship_type):
        return {
            "left_id": left_id,
            "right_id": right_id,
            "left_shop": left.get("shop"),
            "right_shop": right.get("shop"),
            "decision": "match" if relationship_type == "exact_match" else "review",
            "confidence": 1.0,
            "method": "manual",
            "relationship_type": relationship_type,
            "evidence": {"manual_label": label.get("decision"), "reason": label.get("reason")},
            "conflicts": [],
            "left_product": slim_product(left_id, left),
            "right_product": slim_product(right_id, right),
        }

    def _apply_labels(self, products_by_id, accepted_edges, family_edges):
        key_to_ids = defaultdict(list)
        for product_id, product in products_by_id.items():
            key_to_ids[product_key(product)].append(product_id)
        labels_applied = 0
        for label in self.labels.values():
            left_ids = key_to_ids.get(label.get("left_key"), [])
            right_ids = key_to_ids.get(label.get("right_key"), [])
            if not left_ids or not right_ids:
                continue
            for left_id in left_ids:
                for right_id in right_ids:
                    if left_id.split(":", 1)[0] == right_id.split(":", 1)[0]:
                        continue
                    left = products_by_id[left_id]
                    right = products_by_id[right_id]
                    if label.get("decision") == "accept_exact":
                        edge = self._manual_edge(left_id, right_id, left, right, label, "exact_match")
                        accepted_edges.append(edge)
                        family_edges.append(edge)
                        labels_applied += 1
                    elif label.get("decision") == "same_family":
                        family_edges.append(self._manual_edge(left_id, right_id, left, right, label, "same_family"))
                        labels_applied += 1
        return labels_applied
