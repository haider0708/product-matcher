import hashlib
import html
import json
import re
import statistics
import unicodedata
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .normalization import normalize_brand, normalize_sku, normalize_text, normalize_title, title_tokens
from .state import sha256_json, sha256_text


TITLE_KEYS = {"title", "name", "product_name", "nom", "designation", "label", "titre"}
URL_KEYS = {"url", "link", "product_url", "productUrl", "href", "permalink"}
BRAND_KEYS = {"brand", "marque", "Brand", "Marque", "manufacturer", "fabricant", "vendor"}
SKU_KEYS = {
    "sku",
    "SKU",
    "reference",
    "Reference",
    "ref",
    "Référence",
    "RÃ©fÃ©rence",
    "code",
    "Code",
    "product_reference",
    "mpn",
    "model",
    "Modèle",
    "ModÃ¨le",
}
BARCODE_KEYS = {"ean", "gtin", "barcode", "bar_code", "code_barre", "Code EAN", "EAN", "GTIN", "upc"}
DESC_KEYS = {"description", "overview", "short_description", "long_description", "desc", "summary"}
PRICE_KEYS = {"price", "regular_price", "sale_price", "old_price", "final_price", "prix", "current_price"}
STOCK_KEYS = {"availability", "available", "stock", "in_stock", "store_availability", "is_available"}

GENERIC_BAD_IDS = {"", "0", "1", "2", "3", "4", "5", "na", "n/a", "none", "null", "-", "--"}
LISTING_SEGMENTS = {"marque", "brand", "brands", "categorie", "category", "collections", "catalogue", "search"}
ERROR_HINTS = {"not_a_product", "not a product", "captcha", "access denied", "page introuvable", "404", "forbidden"}
UNSAFE_PRIMARY_SKU_SHOPS = {"try_and_buy", "tunewtec"}
BRAND_LEXICON = {
    "apple",
    "samsung",
    "hp",
    "lenovo",
    "dell",
    "asus",
    "acer",
    "msi",
    "gigabyte",
    "huawei",
    "xiaomi",
    "redmi",
    "oppo",
    "honor",
    "realme",
    "infinix",
    "tecno",
    "nokia",
    "motorola",
    "sony",
    "lg",
    "toshiba",
    "hisense",
    "tcl",
    "condor",
    "brandt",
    "beko",
    "bosch",
    "whirlpool",
    "smeg",
    "ariston",
    "indesit",
    "teka",
    "candy",
    "haier",
    "midea",
    "gree",
    "telefunken",
    "focus",
    "maxwell",
    "tefal",
    "moulinex",
    "kenwood",
    "epson",
    "canon",
    "brother",
    "pantum",
    "logitech",
    "razer",
    "redragon",
    "kingston",
    "sandisk",
    "seagate",
    "jbl",
    "anker",
}
STOP_TOKENS = {
    "avec",
    "sans",
    "pour",
    "pack",
    "promo",
    "noir",
    "blanc",
    "gris",
    "bleu",
    "rouge",
    "vert",
    "silver",
    "inox",
    "smart",
    "ultra",
    "pro",
    "max",
    "mini",
    "gaming",
    "gamer",
    "prix",
    "tunis",
    "tunisie",
}
MODEL_RE = re.compile(
    r"\b(?=[A-Z0-9-]{5,}\b)(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z]{1,8}[A-Z0-9]*-?[A-Z0-9-]*\b"
)


@dataclass
class RetailCatalog:
    products: list
    non_products: list
    shop_reliability: dict
    summary: dict


def discover_shop_files(input_root):
    root = Path(input_root)
    return {
        path.parent.name: path
        for path in sorted(root.glob("*/products_detailed.json"))
        if path.is_file()
    }


def load_retail_catalog(input_root):
    products = []
    non_products = []
    summary = Counter()
    for shop, path in discover_shop_files(input_root).items():
        raw_rows = load_json_rows(path)
        summary["raw_rows"] += len(raw_rows)
        canonical, rejected, duplicate_rows = canonicalize_shop_rows(shop, raw_rows)
        products.extend(canonical)
        non_products.extend(rejected)
        summary["duplicate_rows_merged"] += duplicate_rows

    reliability = compute_shop_identifier_reliability(products)
    for product in products:
        product["shop_identifier_reliability"] = reliability.get(product["shop"], {})
        reliability_label = product["shop_identifier_reliability"].get("sku_reliability", "generally_usable_after_risk_scoring")
        product["sku_trust"] = "unsafe" if reliability_label == "unsafe_as_primary_identifier" else (
            "corroborate" if reliability_label == "use_with_corroboration_only" else "trusted"
        )
        for identifier in product.get("identifiers", []):
            if identifier["family"] == "sku":
                identifier["trusted_primary"] = product["sku_trust"] == "trusted"
        product["identifier_reliability"] = identifier_reliability(product.get("identifiers", []))

    summary["canonical_products"] = len(products)
    summary["non_product_or_error"] = len(non_products)
    summary["shop_count"] = len(discover_shop_files(input_root))
    return RetailCatalog(products=products, non_products=non_products, shop_reliability=reliability, summary=dict(summary))


def load_json_rows(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("products", "items", "data", "results"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    return []


def canonicalize_shop_rows(shop, rows):
    groups = defaultdict(list)
    rejected = []
    for index, row in enumerate(rows):
        flat = flatten(row)
        title, title_source = extract_title(flat)
        url = first_value(flat, URL_KEYS)
        text = normalize_free_text(" ".join([title, url, first_value(flat, DESC_KEYS)]))
        if is_non_product(url, title, text):
            rejected.append({"shop": shop, "row_index": index, "url": url, "reason": "non_product_or_error"})
            continue
        key = "url:" + normalize_url(url) if url else "row:" + sha256_json(row)
        groups[key].append((index, row, flat, title, title_source))

    products = []
    duplicate_rows = 0
    for group_key, items in groups.items():
        duplicate_rows += max(0, len(items) - 1)
        best = choose_richest_row(items)
        index, row, flat, title, title_source = best
        merged = merge_group_rows(items, row)
        canonical = canonical_product(shop, index, merged, flatten(merged), title, title_source, len(items))
        products.append(canonical)
    return products, rejected, duplicate_rows


def choose_richest_row(items):
    def score(item):
        _, row, flat, title, _ = item
        return (
            bool(title) * 100
            + bool(extract_brand(flat, normalize_title(title))[0]) * 30
            + len(extract_identifiers(flat)) * 20
            + len(extract_specs(flat)) * 5
            + len(json.dumps(row, ensure_ascii=False))
        )

    return max(items, key=score)


def merge_group_rows(items, preferred_row):
    merged = dict(preferred_row)
    merged_specs = {}
    for _, row, _, _, _ in items:
        if isinstance(row.get("specifications"), dict):
            merged_specs.update(row.get("specifications") or {})
        for key, value in row.items():
            if key not in merged or merged.get(key) in (None, "", [], {}):
                merged[key] = value
    if merged_specs:
        merged["specifications"] = {**merged_specs, **(merged.get("specifications") or {})}
    return merged


def canonical_product(shop, row_index, row, flat, title, title_source, duplicate_group_size):
    normalized_title = normalize_title(title)
    brand, brand_source = extract_brand(flat, normalized_title)
    identifiers = extract_identifiers(flat)
    normalized_sku = next((item["norm"] for item in identifiers if item["family"] == "sku"), "")
    specs = dict(row.get("specifications") or {})
    text = " ".join([title, brand, first_value(flat, DESC_KEYS), json.dumps(specs, ensure_ascii=False)])
    model_tokens = extract_model_tokens(text)
    variant_facts = extract_variant_facts(text)
    url = first_value(flat, URL_KEYS)
    stable_id = stable_product_id(shop, url, row)
    product_kind = infer_product_kind(text)
    model_reference = model_tokens[0] if model_tokens else ""
    family_key = build_family_key(brand, product_kind, model_reference, normalized_title)
    variant_signature = build_variant_signature(variant_facts)
    product = {
        **row,
        "shop": shop,
        "id": stable_id,
        "stable_id": stable_id,
        "source_row_index": row_index,
        "title": title,
        "title_source": title_source,
        "normalized_title": normalized_title,
        "title_fingerprint": title_fingerprint(normalized_title),
        "title_tokens": sorted(set(title_tokens(title))),
        "brand": row.get("brand") or brand,
        "normalized_brand": normalize_brand(brand),
        "brand_source": brand_source,
        "sku": row.get("sku") or next((item["raw"] for item in identifiers if item["family"] == "sku"), None),
        "normalized_sku": normalized_sku,
        "identifiers": identifiers,
        "identifier_reliability": identifier_reliability(identifiers),
        "model_tokens": model_tokens,
        "model_reference": model_reference,
        "product_kind": product_kind,
        "family_key": family_key,
        "variant_facts": variant_facts,
        "variant_signature": variant_signature,
        "stock_status": stock_status(flat),
        "source_quality": {
            "title": title_source,
            "brand": brand_source,
            "identifier_count": len(identifiers),
            "has_specs": bool(specs),
        },
        "evidence_trace": {
            "title_source": title_source,
            "brand_source": brand_source,
            "duplicate_group_size": duplicate_group_size,
            "identifier_paths": [item.get("path") for item in identifiers],
            "source_row_index": row_index,
        },
        "duplicate_group_size": duplicate_group_size,
        "product_hash": sha256_json({"shop": shop, "url": url, "title": title, "row": row}),
        "profile_input_hash": sha256_json(
            {
                "title": title,
                "brand": brand,
                "ids": identifiers,
                "facts": variant_facts,
                "product_kind": product_kind,
                "model_reference": model_reference,
            }
        ),
        "url": url,
    }
    return product


def stock_status(flat):
    value = normalize_free_text(first_value(flat, STOCK_KEYS))
    if not value:
        return "unknown"
    in_stock_markers = {"true", "1", "oui", "yes", "available", "en stock", "instock", "disponible"}
    out_markers = {"false", "0", "non", "no", "rupture", "hors stock", "out of stock", "indisponible"}
    if value in in_stock_markers or any(marker in value for marker in ["en stock", "disponible", "available"]):
        return "in_stock"
    if value in out_markers or any(marker in value for marker in ["rupture", "hors stock", "out of stock", "indisponible"]):
        return "out_of_stock"
    return "unknown"


def infer_product_kind(text):
    normalized = normalize_title(text)
    token_set = set(normalized.split())
    phrase_checks = [
        ("air_conditioner", {"climatiseur", "btu"}),
        ("refrigerator", {"refrigerateur", "frigo"}),
        ("washing_machine", {"lave", "linge"}),
        ("television", {"tv", "televiseur", "uhd", "qled", "oled"}),
        ("smartphone", {"smartphone", "iphone", "galaxy", "redmi", "oppo", "honor", "5g", "4g"}),
        ("tablet", {"tablette", "ipad", "tab"}),
        ("laptop", {"pc", "portable", "laptop", "notebook", "thinkpad", "ideapad", "vivobook"}),
        ("monitor", {"moniteur", "ecran", "monitor"}),
        ("printer", {"imprimante", "printer", "pixma", "ecotank", "laserjet"}),
        ("ink_or_toner", {"encre", "toner", "cartouche", "bouteille"}),
        ("gpu", {"rtx", "gtx", "radeon", "geforce"}),
        ("storage", {"ssd", "hdd", "disque", "nvme"}),
        ("accessory", {"coque", "chargeur", "cable", "souris", "clavier", "support"}),
    ]
    for kind, markers in phrase_checks:
        if token_set & markers:
            return kind
    return "retail_product"


def build_family_key(brand, product_kind, model_reference, normalized_title):
    tokens = [normalize_brand(brand), product_kind, model_reference]
    if not model_reference:
        tokens.extend(normalized_title.split()[:5])
    return normalize_text(" ".join(token for token in tokens if token))


def build_variant_signature(variant_facts):
    if not variant_facts:
        return ""
    return sha256_json(variant_facts)[:16]


def identifier_reliability(identifiers):
    reliability = {}
    for identifier in identifiers:
        family = identifier.get("family")
        if not family:
            continue
        if identifier.get("trusted_primary"):
            reliability[family] = "trusted"
        elif identifier.get("strength") in {"strong_barcode", "strong_model_like"}:
            reliability[family] = "corroborating"
        elif identifier.get("strength") == "bad":
            reliability[family] = "unsafe"
        else:
            reliability.setdefault(family, "weak")
    return reliability


def stable_product_id(shop, url, row):
    if url:
        return f"{shop}:url:{sha256_text(normalize_url(url))[:24]}"
    return f"{shop}:row:{sha256_json(row)[:24]}"


def flatten(obj):
    values = []
    stack = [("", obj)]
    while stack:
        path, value = stack.pop()
        if isinstance(value, dict):
            for key, child in value.items():
                stack.append((f"{path}.{key}" if path else str(key), child))
        elif isinstance(value, list):
            for child in value[:4]:
                stack.append((f"{path}[]", child))
        elif value is not None and str(value).strip():
            values.append((path, str(value).strip()))
    return values


def first_value(flat, keys):
    for path, value in flat:
        if path.split(".")[-1] in keys:
            return clean_display(value)
    return ""


def extract_title(flat):
    for path, value in flat:
        if path.split(".")[-1] in TITLE_KEYS:
            return clean_display(value), "field"
    slug = slug_from_url(first_value(flat, URL_KEYS))
    if slug:
        return clean_display(slug), "slug"
    return "", "missing"


def extract_brand(flat, normalized_title):
    for path, value in flat:
        if path.split(".")[-1] in BRAND_KEYS or "marque" in normalize_free_text(path):
            candidate = normalize_brand(value)
            if candidate and candidate not in {"non", "oui", "0", "1"}:
                return candidate, "field" if path.split(".")[-1] in BRAND_KEYS else "spec"
    tokens = normalized_title.split()
    for candidate in [" ".join(tokens[:2]), tokens[0] if tokens else ""]:
        if candidate in BRAND_LEXICON:
            return candidate, "title"
    for token in tokens[:10]:
        if token in BRAND_LEXICON:
            return token, "title"
    return "", "missing"


def extract_identifiers(flat):
    identifiers = []
    for family, keys in (("barcode", BARCODE_KEYS), ("sku", SKU_KEYS)):
        for path, raw in flat:
            if path.split(".")[-1] not in keys:
                continue
            normalized = normalize_sku(raw) if family == "sku" else re.sub(r"\D", "", raw)
            if normalized.lower() in GENERIC_BAD_IDS:
                continue
            identifiers.append(
                {
                    "family": family,
                    "path": path,
                    "raw": clean_display(raw),
                    "norm": normalized,
                    "strength": identifier_strength(normalized, family),
                    "trusted_primary": family == "barcode",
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


def extract_specs(flat):
    return [
        (path, value)
        for path, value in flat
        if any(token in normalize_free_text(path) for token in ("spec", "marque", "modele", "reference", "capacite"))
    ]


def extract_model_tokens(text):
    raw = fix_mojibake(str(text or "")).upper()
    tokens = set()
    for match in MODEL_RE.findall(raw):
        normalized = normalize_sku(match).lower()
        if len(normalized) >= 5 and not normalized.isdigit():
            tokens.add(normalized)
    for token in normalize_title(text).split():
        if any(char.isalpha() for char in token) and any(char.isdigit() for char in token) and len(token) >= 5:
            tokens.add(token)
    return sorted(tokens)


def extract_variant_facts(text):
    normalized = normalize_title(text)
    facts = {}
    patterns = {
        "ram_gb": r"(?<!\d)(\d{1,3})\s*go\b",
        "storage_gb": r"(?<!\d)(\d{2,5})\s*go\b",
        "capacity_l": r"(?<!\d)(\d{1,4})\s*l\b",
        "power_w": r"(?<!\d)(\d{2,5})\s*w\b",
        "refresh_rate_hz": r"(?<!\d)(\d{2,4})\s*hz\b",
    }
    for key, pattern in patterns.items():
        values = sorted({int(match) for match in re.findall(pattern, normalized)})
        if values:
            facts[key] = values
    color = next((token for token in normalized.split() if token in {"noir", "blanc", "gris", "bleu", "rouge", "vert", "silver", "inox"}), None)
    if color:
        facts["color"] = color
    if any(token in normalized.split() for token in {"pack", "bundle", "offert", "offerte", "avec"}):
        facts["bundle"] = True
    return facts


def compute_shop_identifier_reliability(products):
    by_shop = defaultdict(list)
    for product in products:
        by_shop[product["shop"]].append(product)

    reliability = {}
    for shop, items in by_shop.items():
        sku_index = defaultdict(list)
        for item in items:
            if item.get("normalized_sku"):
                sku_index[item["normalized_sku"]].append(item)
        repeated_groups = {sku: values for sku, values in sku_index.items() if len(values) > 1}
        polluted_products = set()
        max_same_sku = 0
        polluted_groups = 0
        for sku, values in repeated_groups.items():
            max_same_sku = max(max_same_sku, len(values))
            title_sets = [set(value.get("title_tokens") or []) for value in values]
            similarities = [
                jaccard(left, right)
                for left, right in zip(title_sets, title_sets[1:])
            ]
            median_similarity = statistics.median(similarities) if similarities else 1.0
            distinct_titles = len({value.get("normalized_title") for value in values})
            if len(values) >= 5 and distinct_titles >= 5 and median_similarity < 0.65:
                polluted_groups += 1
                polluted_products.update(value["stable_id"] for value in values)
        polluted_pct = len(polluted_products) / max(1, len(items))
        if shop in UNSAFE_PRIMARY_SKU_SHOPS or polluted_pct > 0.05 or max_same_sku > 20:
            label = "unsafe_as_primary_identifier"
        elif polluted_pct > 0.01 or max_same_sku > 8:
            label = "use_with_corroboration_only"
        else:
            label = "generally_usable_after_risk_scoring"
        reliability[shop] = {
            "sku_reliability": label,
            "canonical_products": len(items),
            "sku_values": len(sku_index),
            "repeated_sku_values": len(repeated_groups),
            "polluted_sku_groups": polluted_groups,
            "polluted_sku_products": len(polluted_products),
            "polluted_sku_products_pct": round(polluted_pct, 4),
            "max_same_sku_products": max_same_sku,
        }
    return reliability


def title_fingerprint(normalized_title):
    tokens = [token for token in normalized_title.split() if len(token) > 1 and token not in STOP_TOKENS]
    return " ".join(sorted(tokens)) if len(tokens) >= 3 else ""


def jaccard(left, right):
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def is_non_product(url, title, text):
    if any(hint in text for hint in ERROR_HINTS):
        return True
    if title:
        return False
    if not url:
        return True
    parsed = urllib.parse.urlparse(url)
    segments = [segment.lower() for segment in parsed.path.split("/") if segment]
    return len(segments) <= 2 and any(segment in LISTING_SEGMENTS for segment in segments)


def slug_from_url(url):
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    segments = [segment for segment in parsed.path.split("/") if segment]
    if not segments:
        return ""
    if len(segments) <= 2 and segments[0].lower() in LISTING_SEGMENTS:
        return ""
    slug = urllib.parse.unquote(segments[-1])
    slug = re.sub(r"\.(html?|php|aspx)$", "", slug, flags=re.I)
    slug = re.sub(r"[-_]+", " ", slug)
    return re.sub(r"\b\d{3,}$", "", slug).strip()


def normalize_url(url):
    return str(url or "").strip().rstrip("/").lower()


def clean_display(value):
    value = fix_mojibake(str(value or ""))
    value = html.unescape(re.sub(r"<[^>]+>", " ", value))
    return re.sub(r"\s+", " ", value).strip()


def normalize_free_text(value):
    value = fix_mojibake(str(value or ""))
    value = html.unescape(value)
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.lower()
    value = re.sub(r"[^a-z0-9./_-]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def fix_mojibake(value):
    value = str(value or "")
    if "Ã" in value or "Â" in value or "â" in value:
        try:
            repaired = value.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
            if repaired and len(repaired) >= len(value) * 0.5:
                return repaired
        except Exception:
            pass
    return value
