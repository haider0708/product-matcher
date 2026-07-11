"""Identifier extraction (SKU / barcode) and shop-level SKU trust scoring."""

import re
import statistics
from collections import defaultdict

from .text import clean_display, normalize_sku

SKU_KEYS = {
    "sku",
    "reference",
    "ref",
    "référence",
    "code",
    "product_reference",
    "mpn",
    "model",
    "modèle",
    "product_id",
    "item_code",
}
BARCODE_KEYS = {"ean", "gtin", "barcode", "bar_code", "code_barre", "code ean", "upc", "ean13"}

GENERIC_BAD_IDS = {"", "0", "1", "2", "3", "4", "5", "na", "n/a", "none", "null", "-", "--", "nd", "nc"}

# Shops whose SKU field is known-polluted (verified in the v2 reliability studies).
KNOWN_UNSAFE_SKU_SHOPS = {"try_and_buy", "tunewtec"}


def extract_identifiers(flat_items):
    """From flattened (path, value) rows, pull barcodes and SKUs with strength labels.

    SKU fields holding several codes at once ("82LX00CFFG LAP-LN827") are split so
    each part becomes its own identifier — this is what makes cross-shop exact-SKU
    matching work when shops append internal codes.
    """
    identifiers = []
    seen = set()
    for family, keys in (("barcode", BARCODE_KEYS), ("sku", SKU_KEYS)):
        for path, raw in flat_items:
            leaf = path.split(".")[-1].lower()
            if leaf not in keys:
                continue
            if family == "barcode":
                parts = [re.sub(r"\D", "", str(raw))]
            else:
                raw_parts = re.split(r"[\s,;/|]+", str(raw).strip())
                parts = [normalize_sku(part) for part in raw_parts if part]
                whole = normalize_sku(raw)
                if whole and whole not in parts:
                    parts.append(whole)
            for normalized in parts:
                if not normalized or normalized.lower() in GENERIC_BAD_IDS:
                    continue
                dedupe_key = (family, normalized)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                identifiers.append(
                    {
                        "family": family,
                        "path": path,
                        "raw": clean_display(raw),
                        "norm": normalized,
                        "strength": identifier_strength(normalized, family),
                    }
                )
    return identifiers


def identifier_strength(value, family):
    if family == "barcode":
        return "strong_barcode" if re.fullmatch(r"\d{8,14}", value) else "weak_barcode"
    if len(value) < 4:
        return "bad"
    if re.fullmatch(r"\d{1,5}", value):
        return "collision_prone_numeric"
    if re.search(r"[A-Z]", value) and re.search(r"\d", value) and len(value) >= 6:
        return "strong_model_like"
    if len(value) >= 8:
        return "medium_long_text"
    return "medium"


def compute_shop_sku_reliability(products):
    """Per-shop SKU trust: detects shops whose SKU field maps one value to many unrelated products.

    Returns {shop: {"label": ..., stats...}} where label is one of
    trusted / corroborate / unsafe.
    """
    by_shop = defaultdict(list)
    for product in products:
        by_shop[product["shop"]].append(product)

    result = {}
    for shop, items in by_shop.items():
        sku_groups = defaultdict(list)
        for item in items:
            sku = item.get("normalized_sku")
            if sku:
                sku_groups[sku].append(item)

        polluted_products: set[str] = set()
        polluted_groups = 0
        max_same_sku = 0
        for members in sku_groups.values():
            if len(members) < 2:
                continue
            max_same_sku = max(max_same_sku, len(members))
            token_sets = [set(m.get("title_tokens") or []) for m in members]
            sims = [_jaccard(a, b) for a, b in zip(token_sets, token_sets[1:])]
            median_sim = statistics.median(sims) if sims else 1.0
            distinct_titles = len({m.get("normalized_title") for m in members})
            if len(members) >= 5 and distinct_titles >= 5 and median_sim < 0.65:
                polluted_groups += 1
                polluted_products.update(m["id"] for m in members)

        polluted_pct = len(polluted_products) / max(1, len(items))
        if shop in KNOWN_UNSAFE_SKU_SHOPS or polluted_pct > 0.05 or max_same_sku > 20:
            label = "unsafe"
        elif polluted_pct > 0.01 or max_same_sku > 8:
            label = "corroborate"
        else:
            label = "trusted"

        result[shop] = {
            "label": label,
            "products": len(items),
            "sku_values": len(sku_groups),
            "polluted_groups": polluted_groups,
            "polluted_products": len(polluted_products),
            "polluted_pct": round(polluted_pct, 4),
            "max_same_sku": max_same_sku,
        }
    return result


def _jaccard(left, right):
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
