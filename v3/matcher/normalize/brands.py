"""Brand normalization: alias table + seed lexicon + data-driven expansion + fuzzy reconciliation."""

from collections import Counter

from rapidfuzz import fuzz

from .text import normalize_free_text, normalize_text

BRAND_ALIASES = {
    "hewlett packard": "hp",
    "hp inc": "hp",
    "hp inc.": "hp",
    "microsoft corporation": "microsoft",
    "lg electronics": "lg",
    "jbl by harman": "jbl",
    "tp link": "tp link",
    "tp-link": "tp link",
    "western digital": "wd",
    "s a m s u n g": "samsung",
}

SEED_BRANDS = {
    "acer",
    "anker",
    "apple",
    "ariston",
    "asus",
    "aoc",
    "baseus",
    "beko",
    "benq",
    "bosch",
    "brandt",
    "braun",
    "brother",
    "candy",
    "canon",
    "condor",
    "corsair",
    "cougar",
    "dell",
    "deli",
    "dlink",
    "ecoflow",
    "epson",
    "focus",
    "gamdias",
    "genius",
    "gigabyte",
    "gree",
    "haier",
    "havit",
    "hisense",
    "honor",
    "hp",
    "huawei",
    "hyperx",
    "indesit",
    "infinix",
    "intel",
    "jbl",
    "kenwood",
    "kingston",
    "krups",
    "lenovo",
    "lexar",
    "lg",
    "logitech",
    "marshall",
    "maxwell",
    "microsoft",
    "midea",
    "mi",
    "moulinex",
    "msi",
    "nikon",
    "nokia",
    "oppo",
    "orient",
    "pantum",
    "philips",
    "poco",
    "razer",
    "redmi",
    "redragon",
    "realme",
    "ricoh",
    "rowenta",
    "samsung",
    "sandisk",
    "seagate",
    "sharp",
    "smeg",
    "sony",
    "spirit",
    "tcl",
    "tecno",
    "tefal",
    "teka",
    "telefunken",
    "toshiba",
    "trust",
    "ugreen",
    "vivo",
    "wd",
    "whirlpool",
    "xiaomi",
    "xigmatek",
    "xpg",
    "zotac",
    "zte",
}

_NOISE_BRAND_VALUES = {
    "",
    "non",
    "oui",
    "no",
    "yes",
    "0",
    "1",
    "na",
    "n/a",
    "none",
    "null",
    "autre",
    "autres",
    "generique",
    "generic",
}


def normalize_brand(value):
    brand = normalize_text(value)
    return BRAND_ALIASES.get(brand, brand)


def build_brand_lexicon(products, min_shops=2, min_count=5):
    """Expand the seed lexicon with brand values that appear in several shops.

    A brand string observed in `min_shops`+ distinct shops with `min_count`+ products
    is trusted as a real brand (cross-shop agreement filters shop-specific noise).
    """
    counts: Counter[str] = Counter()
    shops_seen: dict[str, set] = {}
    for product in products:
        brand = normalize_brand(product.get("raw_brand") or product.get("brand") or "")
        if not brand or brand in _NOISE_BRAND_VALUES or len(brand) < 2:
            continue
        counts[brand] += 1
        shops_seen.setdefault(brand, set()).add(product.get("shop"))
    learned = {
        brand
        for brand, count in counts.items()
        if count >= min_count and len(shops_seen.get(brand, ())) >= min_shops
    }
    return SEED_BRANDS | learned


def extract_brand(row_brand, normalized_title, spec_values, lexicon=None):
    """Return (brand, source). Priority: explicit field > spec > title lexicon hit."""
    lexicon = lexicon or SEED_BRANDS

    candidate = normalize_brand(row_brand)
    if candidate and candidate not in _NOISE_BRAND_VALUES:
        return candidate, "field"

    for value in spec_values:
        candidate = normalize_brand(value)
        if candidate and candidate not in _NOISE_BRAND_VALUES and candidate in lexicon:
            return candidate, "spec"

    tokens = normalized_title.split()
    two_gram = " ".join(tokens[:2])
    if two_gram in lexicon:
        return two_gram, "title"
    for token in tokens[:10]:
        if token in lexicon:
            return token, "title"
    return "", "missing"


def reconcile_brand(brand, lexicon, min_score=92):
    """Snap near-duplicate spellings onto lexicon entries (e.g. 'samsungg' -> 'samsung')."""
    if not brand or brand in lexicon:
        return brand
    best, best_score = brand, 0.0
    for known in lexicon:
        if abs(len(known) - len(brand)) > 2:
            continue
        score = fuzz.ratio(brand, known)
        if score > best_score:
            best, best_score = known, score
    return best if best_score >= min_score else brand


def spec_brand_values(flat_items):
    """Pull values from flattened rows whose key path looks like a brand field."""
    values = []
    for path, value in flat_items:
        path_norm = normalize_free_text(path)
        if "marque" in path_norm or "brand" in path_norm or "fabricant" in path_norm or "vendor" in path_norm:
            values.append(value)
    return values
