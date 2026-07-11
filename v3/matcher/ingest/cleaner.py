"""Row canonicalization: repair, filter, dedupe-merge, and build canonical products."""

import re
import urllib.parse
from collections import Counter, defaultdict

from ..normalize.attributes import extract_attributes
from ..normalize.brands import (
    build_brand_lexicon,
    extract_brand,
    reconcile_brand,
    spec_brand_values,
)
from ..normalize.identifiers import (
    compute_shop_sku_reliability,
    extract_identifiers,
)
from ..normalize.text import (
    clean_display,
    normalize_free_text,
    normalize_title,
    title_fingerprint,
    title_tokens,
)
from ..util import sha256_json, sha256_text
from .loader import flatten

TITLE_KEYS = {"title", "name", "product_name", "nom", "designation", "label", "titre"}
URL_KEYS = {"url", "link", "product_url", "producturl", "href", "permalink"}
DESC_KEYS = {"description", "overview", "short_description", "long_description", "desc", "summary"}
PRICE_KEYS = {"price", "current_price", "final_price", "sale_price", "prix"}
OLD_PRICE_KEYS = {"old_price", "regular_price", "list_price", "prix_barre"}
STOCK_KEYS = {"availability", "available", "stock", "in_stock", "store_availability", "is_available"}
CATEGORY_KEYS = {"top_category", "category", "categorie", "main_category"}

ERROR_HINTS = {
    "not_a_product",
    "not a product",
    "captcha",
    "access denied",
    "page introuvable",
    "404",
    "forbidden",
    "erreur",
}
LISTING_SEGMENTS = {
    "marque",
    "brand",
    "brands",
    "categorie",
    "category",
    "collections",
    "catalogue",
    "search",
    "promotions",
}

IN_STOCK_MARKERS = {"true", "1", "oui", "yes", "available", "en stock", "instock", "disponible"}
OUT_STOCK_MARKERS = {
    "false",
    "0",
    "non",
    "no",
    "rupture",
    "hors stock",
    "out of stock",
    "indisponible",
    "epuise",
}


def build_catalog(shop_rows_by_name, min_title_chars=3, progress=None):
    """Two-pass catalog build.

    Pass 1: canonicalize rows per shop (clean, filter, dedupe-merge).
    Pass 2: data-driven brand lexicon, brand reconciliation, shop SKU trust.

    Returns (products, quarantine, field_report, shop_reliability).
    """
    products = []
    quarantine = []
    field_report = {}

    for shop, rows in shop_rows_by_name:
        shop_products, shop_quarantine, report = canonicalize_shop(
            shop, rows, min_title_chars=min_title_chars
        )
        products.extend(shop_products)
        quarantine.extend(shop_quarantine)
        field_report[shop] = report
        if progress:
            progress(shop, len(shop_products), len(shop_quarantine))

    # Pass 2a: brand lexicon learned across all shops, then re-extract missing brands.
    lexicon = build_brand_lexicon(products)
    for product in products:
        if not product["normalized_brand"]:
            brand, source = extract_brand(
                "", product["normalized_title"], product["_spec_brand_values"], lexicon
            )
            if brand:
                product["normalized_brand"] = brand
                product["brand_source"] = source
        product["normalized_brand"] = reconcile_brand(product["normalized_brand"], lexicon)
        del product["_spec_brand_values"]

    # Pass 2b: cross-shop dedup — remove identical products (same URL or same
    # content hash) that appear in multiple shops due to scraping overlap.
    # Different shops with the SAME url are data-ingestion duplicates, not
    # legitimate cross-shop matches, so we keep the richest row.
    products = _dedup_cross_shop(products)

    # Pass 2c: shop-level SKU trust.
    reliability = compute_shop_sku_reliability(products)
    for product in products:
        label = reliability.get(product["shop"], {}).get("label", "trusted")
        product["sku_trust"] = label

    return products, quarantine, field_report, reliability


def _dedup_cross_shop(products):
    """Remove cross-shop duplicates: same URL in different shops, or identical
    content hash within the same shop (different URLs, same product)."""
    seen_urls: dict[str, str] = {}  # normalized_url -> product_id (first occurrence)
    seen_content: dict[tuple[str, str], list[int]] = {}  # (shop, content_hash) -> [indices]
    deduped: list[dict] = []
    dropped = 0

    for product in products:
        url = product.get("url", "")
        norm_url = url.strip().rstrip("/").lower() if url else ""
        ch = product["content_hash"]

        # Cross-shop URL dedup: same URL in different shops = scraping duplicate
        if norm_url and norm_url in seen_urls:
            dropped += 1
            continue

        # Within-shop content-hash dedup: same shop, same content, different URL
        shop = product["shop"]
        key = (shop, ch)
        if key in seen_content:
            # Keep the one with more specs / richer data
            existing_idx = seen_content[key][-1]
            existing = deduped[existing_idx]
            if len(product.get("specifications", {})) > len(existing.get("specifications", {})):
                deduped[existing_idx] = product
            dropped += 1
            continue

        if norm_url:
            seen_urls[norm_url] = product["id"]
        seen_content.setdefault(key, []).append(len(deduped))
        deduped.append(product)

    return deduped


def canonicalize_shop(shop, rows, min_title_chars=3):
    groups = defaultdict(list)
    quarantine = []
    key_counter: Counter[str] = Counter()
    row_count = 0

    for index, row in enumerate(rows):
        row_count += 1
        if not isinstance(row, dict):
            quarantine.append({"shop": shop, "row_index": index, "reason": "not_an_object"})
            continue
        flat = flatten(row)
        for path, _ in flat:
            key_counter[path.split(".")[-1].lower()] += 1

        title, title_source = _extract_title(flat)
        url = _first_value(flat, URL_KEYS)
        probe_text = normalize_free_text(" ".join([title, url, _first_value(flat, DESC_KEYS)]))

        if _is_non_product(url, title, probe_text, min_title_chars):
            quarantine.append(
                {
                    "shop": shop,
                    "row_index": index,
                    "url": url,
                    "title": title,
                    "reason": "non_product_or_error",
                }
            )
            continue

        group_key = "url:" + _normalize_url(url) if url else "row:" + sha256_json(row)
        groups[group_key].append((index, row, flat, title, title_source))

    products = []
    duplicates_merged = 0
    for items in groups.values():
        duplicates_merged += len(items) - 1
        best = max(items, key=_row_richness)
        merged_row = _merge_rows(items, best[1])
        product = _canonical_product(
            shop, best[0], merged_row, flatten(merged_row), best[3], best[4], len(items)
        )
        products.append(product)

    report = {
        "raw_rows": row_count,
        "products": len(products),
        "quarantined": len(quarantine),
        "duplicates_merged": duplicates_merged,
        "top_fields": dict(key_counter.most_common(25)),
    }
    return products, quarantine, report


def _canonical_product(shop, row_index, row, flat, title, title_source, dup_group_size):
    title = clean_display(title)
    normalized_title = normalize_title(title)
    identifiers = extract_identifiers(flat)
    normalized_sku = next((i["norm"] for i in identifiers if i["family"] == "sku"), "")
    sku_set = sorted(
        {
            i["norm"]
            for i in identifiers
            if i["family"] == "sku" and i["strength"] in {"strong_model_like", "medium_long_text", "medium"}
        }
    )
    barcodes = [
        i["norm"] for i in identifiers if i["family"] == "barcode" and i["strength"] == "strong_barcode"
    ]
    specifications = row.get("specifications") if isinstance(row.get("specifications"), dict) else {}

    brand_raw = _first_value(flat, {"brand", "marque", "manufacturer", "fabricant", "vendor"})
    spec_brands = spec_brand_values(flat)
    brand, brand_source = extract_brand(brand_raw, normalized_title, spec_brands)

    url = _first_value(flat, URL_KEYS)
    attrs = extract_attributes(title, specifications)
    product_id = _stable_id(shop, url, row)

    return {
        "id": product_id,
        "shop": shop,
        "url": url,
        "title": title,
        "title_source": title_source,
        "normalized_title": normalized_title,
        "title_tokens": sorted(set(title_tokens(title))),
        "title_fp": title_fingerprint(title),
        "brand": clean_display(brand_raw) or brand,
        "raw_brand": brand_raw,
        "normalized_brand": brand,
        "brand_source": brand_source,
        "_spec_brand_values": spec_brands,
        "sku": next((i["raw"] for i in identifiers if i["family"] == "sku"), None),
        "normalized_sku": normalized_sku,
        "sku_set": sku_set,
        "barcodes": barcodes,
        "identifiers": identifiers,
        "price": _parse_price(_first_value(flat, PRICE_KEYS)),
        "old_price": _parse_price(_first_value(flat, OLD_PRICE_KEYS)),
        "stock_status": _stock_status(flat),
        "category": clean_display(_first_value(flat, CATEGORY_KEYS)),
        "overview": clean_display(_first_value(flat, DESC_KEYS))[:600],
        "specifications": specifications,
        "attrs": attrs,
        "dup_group_size": dup_group_size,
        "source_row_index": row_index,
        "content_hash": sha256_json(
            {"t": title, "b": brand, "s": normalized_sku, "sp": specifications, "u": url}
        ),
    }


def _row_richness(item):
    _, row, flat, title, _ = item
    import json as _json

    return (
        bool(title) * 100
        + len([1 for p, _ in flat if p.split(".")[-1].lower() in {"brand", "marque"}]) * 30
        + len(extract_identifiers(flat)) * 20
        + len(row.get("specifications") or {}) * 5
        + len(_json.dumps(row, ensure_ascii=False, default=str))
    )


def _merge_rows(items, preferred_row):
    merged = dict(preferred_row)
    merged_specs = {}
    for _, row, _, _, _ in items:
        if isinstance(row.get("specifications"), dict):
            merged_specs.update(row["specifications"])
        for key, value in row.items():
            if key not in merged or merged.get(key) in (None, "", [], {}):
                merged[key] = value
    if merged_specs:
        merged["specifications"] = {**merged_specs, **(merged.get("specifications") or {})}
    return merged


def _extract_title(flat):
    for path, value in flat:
        if path.split(".")[-1].lower() in TITLE_KEYS:
            return clean_display(value), "field"
    slug = _slug_from_url(_first_value(flat, URL_KEYS))
    if slug:
        return clean_display(slug), "slug"
    return "", "missing"


def _first_value(flat, keys):
    for path, value in flat:
        if path.split(".")[-1].lower() in keys:
            return clean_display(value)
    return ""


def _is_non_product(url, title, probe_text, min_title_chars):
    if any(hint in probe_text for hint in ERROR_HINTS):
        return True
    if title and len(title) >= min_title_chars:
        return False
    if not url:
        return True
    parsed = urllib.parse.urlparse(url)
    segments = [s.lower() for s in parsed.path.split("/") if s]
    return len(segments) <= 2 and any(s in LISTING_SEGMENTS for s in segments)


def _slug_from_url(url):
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    segments = [s for s in parsed.path.split("/") if s]
    if not segments:
        return ""
    if len(segments) <= 2 and segments[0].lower() in LISTING_SEGMENTS:
        return ""
    slug = urllib.parse.unquote(segments[-1])
    slug = re.sub(r"\.(html?|php|aspx)$", "", slug, flags=re.I)
    slug = re.sub(r"[-_]+", " ", slug)
    return re.sub(r"\b\d{3,}$", "", slug).strip()


def _normalize_url(url):
    return str(url or "").strip().rstrip("/").lower()


def _stable_id(shop, url, row):
    if url:
        return f"{shop}:u:{sha256_text(_normalize_url(url))[:20]}"
    return f"{shop}:r:{sha256_json(row)[:20]}"


def _parse_price(value):
    if not value:
        return None
    text = str(value).replace(" ", "").replace(",", ".")
    match = re.search(r"(\d+(?:\.\d{1,3})?)", text)
    if not match:
        return None
    try:
        price = float(match.group(1))
    except ValueError:
        return None
    return price if price > 0 else None


def _stock_status(flat):
    value = normalize_free_text(_first_value(flat, STOCK_KEYS))
    if not value:
        return "unknown"
    if value in IN_STOCK_MARKERS or any(m in value for m in ("en stock", "disponible", "available")):
        return "in_stock"
    if value in OUT_STOCK_MARKERS or any(
        m in value for m in ("rupture", "hors stock", "out of stock", "indisponible")
    ):
        return "out_of_stock"
    return "unknown"
