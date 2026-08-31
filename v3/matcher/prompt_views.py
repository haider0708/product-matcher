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


def _evidence_summary(pair, left, right):
    """Human-readable why-am-I-seeing-this, assembled from signals already computed.

    The adjudication prompt asks for a verdict only -- no prose -- because reasoning text
    is billed at the output rate over hundreds of thousands of pairs and re-deriving it
    would invalidate every cached verdict. Everything a reviewer actually needs to make
    the call is already in the pair record, so it is composed here for free instead.
    """
    bits = []

    judgement = pair.get("ai_judgement") or {}
    relationship = judgement.get("relationship")
    if relationship:
        confidence = judgement.get("confidence")
        stated = f"{confidence:.2f}" if isinstance(confidence, (int, float)) else "?"
        bits.append(f"model called it {relationship} at {stated}")

    conflicts = list(pair.get("rule_conflicts") or []) + list(judgement.get("conflicts") or [])
    if conflicts:
        bits.append("conflicts: " + ", ".join(sorted(set(conflicts))))

    matched = pair.get("matched_attributes") or []
    if matched:
        bits.append("agrees on: " + ", ".join(sorted(set(matched))))

    lb = left.get("normalized_brand") or left.get("brand")
    rb = right.get("normalized_brand") or right.get("brand")
    if lb and rb:
        bits.append(f"same brand ({lb})" if lb == rb else f"brand differs ({lb} vs {rb})")

    lp, rp = left.get("price"), right.get("price")
    if isinstance(lp, (int, float)) and isinstance(rp, (int, float)) and min(lp, rp) > 0:
        ratio = max(lp, rp) / min(lp, rp)
        # Flagged loudly because a large gap is the single most reliable tell for the
        # aftermarket-vs-original and single-vs-multipack merges this queue exists to catch.
        note = f"price {lp:g} vs {rp:g}"
        bits.append(f"{note} ({ratio:.1f}x apart)" if ratio >= 1.5 else note)

    emb_sim = pair.get("emb_sim")
    if isinstance(emb_sim, (int, float)):
        bits.append(f"embedding similarity {emb_sim:.3f}")

    return "; ".join(bits)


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
        "evidence_summary": _evidence_summary(pair, left, right),
        "ai_judgement": pair.get("ai_judgement"),
    }
