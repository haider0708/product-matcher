"""Deterministic pair scoring: attribute compatibility, conflicts, trusted-SKU fast path."""

import re
from collections import defaultdict

from ..normalize.attributes import sourcing_of

HARD_CONFLICTS = {
    "brand_conflict",
    "cpu_conflict",
    "gpu_conflict",
    "model_conflict",
    "network_conflict",
    "screen_conflict",
    "size_marker_conflict",
    "sourcing_conflict",
    "tier_conflict",
}

SOFT_CONFLICTS = {
    "ram_conflict",
    "storage_conflict",
    "color_conflict",
    "bundle_marker",
    "capacity_conflict",
    "pack_size_conflict",
    "sku_mismatch",
    "untrusted_sku",
}


def score_pair(left, right, emb_sim=None, bm25=None):
    """Score one cross-shop pair. Returns dict with decision/confidence/conflicts/evidence.

    decision in {"match", "reject", "uncertain"}; router maps these to final routes.
    """
    left_attrs = left.get("attrs") or {}
    right_attrs = right.get("attrs") or {}
    conflicts, matches = _compatibility(left, right, left_attrs, right_attrs)

    left_skus = set(left.get("sku_set") or ([left["normalized_sku"]] if left.get("normalized_sku") else []))
    right_skus = set(
        right.get("sku_set") or ([right["normalized_sku"]] if right.get("normalized_sku") else [])
    )
    shared_skus = left_skus & right_skus
    same_sku = bool(shared_skus)
    trusted_same_sku = same_sku and left.get("sku_trust") == "trusted" and right.get("sku_trust") == "trusted"
    same_barcode = bool(set(left.get("barcodes") or []) & set(right.get("barcodes") or []))

    if same_sku and not trusted_same_sku:
        conflicts.add("untrusted_sku")
    elif left_skus and right_skus and not shared_skus:
        conflicts.add("sku_mismatch")

    # --- fast paths ---
    if same_barcode and "brand_conflict" not in conflicts:
        if conflicts & (HARD_CONFLICTS | {"ram_conflict", "storage_conflict", "bundle_marker"}):
            return _result("uncertain", 0.85, "barcode", conflicts, matches, emb_sim, bm25)
        return _result("match", 0.99, "barcode", conflicts, matches, emb_sim, bm25)

    if trusted_same_sku and "brand_conflict" not in conflicts:
        if conflicts & (
            HARD_CONFLICTS | {"ram_conflict", "storage_conflict", "color_conflict", "bundle_marker"}
        ):
            return _result("uncertain", 0.85, "sku", conflicts, matches, emb_sim, bm25)
        return _result("match", 0.98, "sku", conflicts, matches, emb_sim, bm25)

    if conflicts & HARD_CONFLICTS:
        return _result("reject", 0.05, "rules", conflicts, matches, emb_sim, bm25)

    # --- weighted score ---
    title_sim = _title_similarity(left, right)
    price_sim = _price_similarity(left.get("price"), right.get("price"))
    attr_score = min(1.0, len(matches) / 3.0)
    emb_score = emb_sim if emb_sim is not None else title_sim
    lex_score = bm25 if bm25 is not None else title_sim

    same_brand = bool(
        left.get("normalized_brand") and left.get("normalized_brand") == right.get("normalized_brand")
    )
    exact_title = set(left.get("title_tokens") or ()) == set(right.get("title_tokens") or ())

    if exact_title and same_brand:
        confidence = 0.95 if not conflicts else 0.85
        decision = "match" if confidence >= 0.92 else "uncertain"
        return _result(decision, confidence, "exact_title", conflicts, matches, emb_sim, bm25)

    confidence = (
        0.32 * title_sim
        + 0.24 * emb_score
        + 0.10 * lex_score
        + 0.20 * attr_score
        + 0.09 * price_sim
        + 0.05 * (1.0 if same_brand else 0.0)
    )

    if same_brand and len(matches) >= 3 and title_sim >= 0.68 and not conflicts:
        return _result("match", max(0.93, round(confidence, 4)), "rules", conflicts, matches, emb_sim, bm25)

    if confidence >= 0.92 and not conflicts:
        decision = "match"
    else:
        decision = "uncertain"
    return _result(decision, round(confidence, 4), "rules", conflicts, matches, emb_sim, bm25)


def _result(decision, confidence, method, conflicts, matches, emb_sim, bm25):
    return {
        "decision": decision,
        "confidence": float(confidence),
        "method": method,
        "conflicts": sorted(conflicts),
        "matched_attributes": sorted(matches),
        "emb_sim": emb_sim,
        "bm25": bm25,
    }


def _compatibility(left, right, la, ra):
    conflicts = set()
    matches = set()

    lb, rb = left.get("normalized_brand"), right.get("normalized_brand")
    if lb and rb:
        if lb == rb:
            matches.add("brand")
        else:
            conflicts.add("brand_conflict")

    if _model_conflict(la, ra):
        conflicts.add("model_conflict")
    elif set(la.get("model_tokens") or ()) & set(ra.get("model_tokens") or ()):
        matches.add("model_token")

    for key, conflict_name in (
        ("ram_gb", "ram_conflict"),
        ("storage_gb", "storage_conflict"),
        ("cpu", "cpu_conflict"),
        ("gpu", "gpu_conflict"),
        ("network", "network_conflict"),
        ("resolution", "resolution_conflict"),
        ("capacity_l", "capacity_conflict"),
        ("pack_size", "pack_size_conflict"),
    ):
        lv, rv = la.get(key), ra.get(key)
        if lv and rv:
            if lv == rv:
                matches.add(key)
            else:
                conflicts.add(conflict_name)

    ls, rs = la.get("screen_in"), ra.get("screen_in")
    if ls and rs:
        if abs(ls - rs) <= 0.2:
            matches.add("screen_in")
        else:
            conflicts.add("screen_conflict")

    lc, rc = la.get("color"), ra.get("color")
    if lc and rc:
        if lc == rc:
            matches.add("color")
        else:
            conflicts.add("color_conflict")

    # Both sides must declare a tier, like every other conflict rule here. `lt or rt` made
    # this the sole exception, and tier markers are mined from spec-sheet prose with
    # TIER_TOKENS = {air, lite, max, mini, plus, pro, se, ultra} -- ordinary French and
    # technical words. One shop writing "Ultra HD" or "refroidissement a air" in its
    # specifications was enough to raise a HARD conflict against a byte-identical title at
    # another shop, rejecting it at confidence 0.05 before the reranker or Opus ever saw
    # it, and (since hard rejects became clustering constraints) blocking it transitively
    # too. An unstated tier is unknown, not "no tier".
    lt, rt = set(la.get("tiers") or ()), set(ra.get("tiers") or ())
    if lt and rt:
        if lt == rt:
            matches.add("tier")
        else:
            conflicts.add("tier_conflict")

    lm, rm = la.get("size_marker"), ra.get("size_marker")
    if lm and rm and lm != rm:
        conflicts.add("size_marker_conflict")

    if bool(la.get("bundle")) != bool(ra.get("bundle")):
        conflicts.add("bundle_marker")

    # Only fires when both sides declare a sourcing and they disagree; an unmarked title
    # stays unknown rather than being assumed original.
    lsrc, rsrc = _sourcing(left, la), _sourcing(right, ra)
    if lsrc and rsrc and lsrc != rsrc:
        conflicts.add("sourcing_conflict")

    return conflicts, matches


def _sourcing(product, attrs):
    """Prefer the ingested attribute; fall back to the title for pre-existing catalogs."""
    if "sourcing" in attrs:
        return attrs["sourcing"]
    tokens = product.get("title_tokens") or (product.get("normalized_title") or "").split()
    return sourcing_of(tokens)


def _model_conflict(la, ra):
    left_models = set(la.get("model_tokens") or ())
    right_models = set(ra.get("model_tokens") or ())
    if not left_models or not right_models:
        return False
    if _variant_conflict(left_models, right_models):
        return True
    shared = left_models & right_models
    if shared:
        return False
    strong_left = _strong(left_models)
    strong_right = _strong(right_models)
    return bool(strong_left and strong_right)


def _strong(tokens):
    return {t for t in tokens if any(c.isalpha() for c in t) and any(c.isdigit() for c in t) and len(t) >= 4}


def _variant_conflict(left_models, right_models):
    """Same alpha prefix with different numbers (e.g. loq15 vs loq16) is a variant conflict."""
    left_variants = _variants(left_models)
    right_variants = _variants(right_models)
    for prefix, left_nums in left_variants.items():
        right_nums = right_variants.get(prefix)
        if right_nums and left_nums.isdisjoint(right_nums):
            return True
    return False


def _variants(tokens):
    variants = defaultdict(set)
    for token in tokens:
        match = re.match(r"^([a-z]{2,6})(\d{1,5})[a-z]*$", token)
        if match and match.group(1) not in {"go", "gb", "to", "tb"}:
            variants[match.group(1)].add(match.group(2))
    return variants


def _title_similarity(left, right):
    lt = set(left.get("title_tokens") or ())
    rt = set(right.get("title_tokens") or ())
    if not lt or not rt:
        return 0.0
    return len(lt & rt) / len(lt | rt)


def _price_similarity(lp, rp):
    if not lp or not rp:
        return 0.5
    try:
        lv, rv = float(lp), float(rp)
    except (TypeError, ValueError):
        return 0.5
    if lv <= 0 or rv <= 0:
        return 0.5
    return max(0.0, 1.0 - min(abs(lv - rv) / max(lv, rv), 1.0))
