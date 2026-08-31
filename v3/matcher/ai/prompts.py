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
    # Terse verdict shape. Nothing downstream reads a reason or an echoed conflicts
    # list -- pipeline.py routes on relationship + confidence alone and reads both
    # optional fields with a default -- but they were most of the output tokens, and
    # output is billed at 5x input. "id" is the pair's 1-based position in the input
    # rather than its pair_id, which is a 60+ character double hash.
    'Respond ONLY with JSON: {"items":[{"id":1,"rel":"exact_match","conf":0.95}]}. '
    '"rel" is one of exact_match|same_family|related|reject|needs_human. '
    '"conf" is your confidence as a decimal between 0.0 and 1.0. '
    "Emit exactly one item per input pair, in the same order. "
    "No prose, no explanations, no markdown, no extra keys."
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
    """pairs: list of ai_queue payloads.

    Pairs are addressed by 1-based position, not by pair_id. A pair_id is two joined
    content hashes (~60 chars of hex that tokenizes poorly), and the model has to echo
    the identifier back on every verdict, so it is paid for twice per pair. The index
    carries the same information for one token. parse_batch_response maps it back
    using the same ordering this function iterates.
    """
    items = []
    for index, pair in enumerate(pairs, start=1):
        left = products_by_id[pair["left_id"]]
        right = products_by_id[pair["right_id"]]
        items.append(
            {
                "id": index,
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
