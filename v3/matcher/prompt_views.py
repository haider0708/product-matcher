"""Shared review-queue pair view used by the pipeline exporter and the review UI."""


def product_card(product):
    attrs = product.get("attrs") or {}
    return {
        "id": product["id"],
        "shop": product["shop"],
        "title": product.get("title"),
        "url": product.get("url"),
        "brand": product.get("normalized_brand") or product.get("brand"),
        "sku": product.get("sku"),
        "price": product.get("price"),
        "stock_status": product.get("stock_status"),
        "category": product.get("category"),
        "overview": (product.get("overview") or "")[:300],
        "attrs": {k: v for k, v in attrs.items() if v not in (None, [], "", False)},
    }


def review_pair_view(pair_key, pair, left, right):
    return {
        "pair_id": pair_key,
        "left": product_card(left),
        "right": product_card(right),
        "rule_confidence": pair.get("rule_confidence"),
        "rule_conflicts": pair.get("rule_conflicts") or [],
        "matched_attributes": pair.get("matched_attributes") or [],
        "sources": pair.get("sources") or [],
        "emb_sim": pair.get("emb_sim"),
        "review_reason": pair.get("review_reason", "uncertain"),
        "ai_judgement": pair.get("ai_judgement"),
    }
