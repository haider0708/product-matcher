"""Prompt construction for pair adjudication."""

import json

SYSTEM_PROMPT = (
    "You are a strict e-commerce product entity-resolution judge for Tunisian retail shops. "
    "Titles are mostly French. For each candidate pair decide the relationship:\n"
    "- exact_match: the two records describe the SAME sellable product (same model, same variant: "
    "same RAM/storage/color/size/bundle). Prices may differ between shops.\n"
    "- same_family: same product line but a different variant (different capacity, color, RAM, bundle, size).\n"
    "- related: accessory, consumable, spare part, or compatible item of the other product.\n"
    "- reject: different products (different brand, model, or category).\n"
    "- needs_human: genuinely ambiguous even with the evidence given.\n"
    "Be precise: when variant facts conflict, never answer exact_match. "
    'Respond ONLY with JSON: {"items":[{"pair_id":"...","relationship":"...",'
    '"confidence":0.0,"reason":"short reason","conflicts":["..."]}]}. '
    "One item per input pair, keep reasons under 25 words."
)


def product_view(product):
    """Compact product payload for prompts (token-efficient)."""
    attrs = product.get("attrs") or {}
    compact_attrs = {k: v for k, v in attrs.items() if v not in (None, [], False, "") and k != "ean_codes"}
    return {
        "shop": product.get("shop"),
        "title": product.get("title"),
        "brand": product.get("normalized_brand") or product.get("brand"),
        "sku": product.get("normalized_sku") or None,
        "price": product.get("price"),
        "attrs": compact_attrs,
    }


def batch_user_prompt(pairs, products_by_id):
    """pairs: list of ai_queue payloads."""
    items = []
    for pair in pairs:
        left = products_by_id[pair["left_id"]]
        right = products_by_id[pair["right_id"]]
        items.append(
            {
                "pair_id": pair["pair_id"],
                "left": product_view(left),
                "right": product_view(right),
                "rule_hints": {
                    "confidence": pair.get("rule_confidence"),
                    "conflicts": pair.get("rule_conflicts") or [],
                    "matched": pair.get("matched_attributes") or [],
                },
            }
        )
    return json.dumps({"pairs": items}, ensure_ascii=False)
