"""Deterministic blocking retrievers: barcode, SKU, title fingerprint, model tokens,
brand+model, rare tokens, char-LSH bands. Cross-shop pairs only, no global cap."""

import itertools
from collections import Counter, defaultdict

from ..normalize.text import normalize_title

MAX_BLOCK = 200  # safety bound per block; anything larger is a generic value, not a signal
# (dense kNN + BM25 provide the recall backbone; huge blocks are noise, not signal)


def blocking_pairs(products, progress=None):
    """Return ({(left_id, right_id): {sources}}, per_source_stats)."""
    token_freq: Counter[str] = Counter()
    for product in products:
        for token in product.get("title_tokens") or []:
            token_freq[token] += 1

    blocks = defaultdict(set)  # (source, key) -> {product ids}
    by_id_shop = {}
    for product in products:
        pid = product["id"]
        by_id_shop[pid] = product["shop"]
        for source, key in _keys_for(product, token_freq):
            blocks[(source, key)].add(pid)

    pairs: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    stats: Counter[str] = Counter()
    done = 0
    total = len(blocks)
    for (source, _key), ids in blocks.items():
        done += 1
        if progress and done % 5000 == 0:
            progress(done, total)
        if len(ids) < 2 or len(ids) > MAX_BLOCK:
            continue
        for left, right in itertools.combinations(sorted(ids), 2):
            if by_id_shop[left] == by_id_shop[right]:
                continue
            pairs[(left, right)].add(source)
            stats[source] += 1
    if progress:
        progress(total, total)
    return pairs, dict(stats)


def _keys_for(product, token_freq):
    keys = []
    attrs = product.get("attrs") or {}

    for barcode in product.get("barcodes") or []:
        keys.append(("barcode", barcode))

    sku = product.get("normalized_sku")
    if sku:
        source = "sku" if product.get("sku_trust") == "trusted" else "sku_untrusted"
        keys.append((source, sku))

    for identifier in product.get("identifiers") or []:
        if identifier["family"] == "sku" and identifier["strength"] in {
            "strong_model_like",
            "medium_long_text",
        }:
            keys.append(("identifier", identifier["norm"]))

    if product.get("title_fp"):
        keys.append(("title_fp", product["title_fp"]))

    brand = product.get("normalized_brand") or ""
    for model in (attrs.get("model_tokens") or [])[:8]:
        keys.append(("model_token", model))
        if brand:
            keys.append(("brand_model", f"{brand}|{model}"))

    for token in (product.get("title_tokens") or [])[:12]:
        frequency = token_freq.get(token, 0)
        if 2 <= frequency <= 300 and (any(c.isdigit() for c in token) or len(token) >= 6):
            keys.append(("rare_token", token))

    keys.extend(_char_lsh_keys(product))
    return keys


def _char_lsh_keys(product, gram_size=3, bands=6):
    compact = normalize_title(product.get("title") or "").replace(" ", "")
    if len(compact) < gram_size + 2:
        return []
    grams = sorted({compact[i : i + gram_size] for i in range(len(compact) - gram_size + 1)})
    band_size = max(2, len(grams) // bands)
    keys = []
    for start in range(0, len(grams), band_size):
        band = grams[start : start + band_size]
        if len(band) >= 2:
            keys.append(("char_lsh", "|".join(band)))
    return keys[:bands]
