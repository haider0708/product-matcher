import csv
import hashlib
import html
import itertools
import json
import re
import statistics
import unicodedata
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RETAIL = ROOT / "ALL DATA" / "merged_data_new" / "retail"

OUT_JSON = ROOT / "retail_deep_enough_study.json"
OUT_MD = ROOT / "retail_deep_enough_study.md"
OUT_CONTRACT = ROOT / "retail_shop_normalization_contracts.csv"
OUT_PAIR = ROOT / "retail_candidate_pair_channels.csv"
OUT_RISK = ROOT / "retail_deep_identifier_risks.csv"

TITLE_KEYS = {
    "title",
    "name",
    "product_name",
    "nom",
    "designation",
    "label",
    "titre",
    "productTitle",
    "product_title",
}
URL_KEYS = {"url", "link", "product_url", "productUrl", "href", "permalink"}
BRAND_KEYS = {
    "brand",
    "marque",
    "Brand",
    "Marque",
    "manufacturer",
    "fabricant",
    "vendor",
    "make",
}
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
    "referenceProduit",
    "productCode",
}
LOCAL_ID_KEYS = {"id", "product_id", "item_id", "productId"}
BARCODE_KEYS = {
    "ean",
    "gtin",
    "barcode",
    "bar_code",
    "code_barre",
    "Code EAN",
    "EAN",
    "GTIN",
    "upc",
}
PRICE_KEYS = {
    "price",
    "regular_price",
    "sale_price",
    "old_price",
    "final_price",
    "prix",
    "current_price",
    "price_ttc",
    "price_ht",
    "special_price",
}
STOCK_KEYS = {
    "availability",
    "available",
    "stock",
    "in_stock",
    "store_availability",
    "Disponibilité",
    "DisponibilitÃ©",
    "etat_stock",
    "is_available",
}
DESC_KEYS = {
    "description",
    "overview",
    "short_description",
    "long_description",
    "desc",
    "Résumé",
    "resume",
    "details",
    "summary",
}
SPEC_CONTAINER_HINTS = {
    "specifications",
    "specs",
    "features",
    "fiche_technique",
    "technical_details",
    "attributes",
    "caracteristiques",
    "Caractéristiques",
    "CaractÃ©ristiques",
}

GENERIC_BAD_IDS = {
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "00",
    "000",
    "na",
    "n/a",
    "nd",
    "none",
    "null",
    "-",
    "--",
    "sans",
    "aucun",
    "n.c",
    "nc",
    "undefined",
}
ERROR_HINTS = (
    "not_a_product",
    "not a product",
    "captcha",
    "access denied",
    "page introuvable",
    "404",
    "forbidden",
    "internal server error",
)
LISTING_HINTS = (
    "/marque/",
    "/brand/",
    "/categorie/",
    "/category/",
    "/collections/",
    "/catalogue/",
    "/search",
)

STOP_WORDS = set(
    """
    avec sans pour chez dans sur sous plus pack offre promo solde noir blanc gris bleu rouge vert
    rose argent silver gold golden inox transparent rechargeable filaire sans-fil wireless bluetooth
    wifi smart ultra pro max mini neuf original compatible piece pieces lot modele type taille couleur
    puissance capacite garantie ecran led lcd oled qled uhd fhd hd full gaming gamer tunis tunisie
    prix achat vente livraison
    """.split()
)
BRAND_WORDS = set(
    """
    apple samsung hp lenovo dell asus acer msi gigabyte huawei xiaomi redmi oppo honor realme infinix
    tecno nokia motorola sony lg toshiba hisense tcl condor brandt beko bosch whirlpool smeg ariston
    indesit teka candy haier midea gree chigo telefunken maxwell tefal moulinex kenwood ufesa karcher
    philips braun rowenta delonghi krups epson canon brother pantum lexmark kyocera ricoh xerox tplink
    dlink tp-link d-link mercusys tenda ubiquiti mikrotik logitech razer redragon hyperx corsair
    kingston sandisk crucial seagate adata patriot intel amd nvidia zotac palit pny aoc benq viewsonic
    dahua hikvision ezviz imou jbl anker oraimo hoco joyroom baseus belkin westpoint iris evertek
    versus maxcom mibro amazfit fitbit garmin playstation nintendo xbox marshall bose beats sharp
    skyworth vega focus enigma sbs rivacase
    """.split()
)
BRAND_PHRASES = {
    "western digital",
    "cooler master",
    "black decker",
    "black+decker",
    "black&decker",
    "case logic",
    "port designs",
    "white westinghouse",
}

SPEC_CATEGORY_RULES = [
    ("brand", ["marque", "brand", "fabricant", "manufacturer"]),
    ("model_reference", ["modele", "modèle", "model", "reference", "référence", "designation", "sku", "mpn"]),
    ("barcode", ["ean", "gtin", "barcode", "code barre", "upc"]),
    ("cpu", ["processeur", "processor", "cpu", "chipset"]),
    ("gpu", ["carte graphique", "graphic", "gpu", "vga", "rtx", "gtx", "radeon", "geforce"]),
    ("ram", ["ram", "mémoire ram", "memoire ram", "memory", "mémoire", "memoire"]),
    ("storage", ["stockage", "disque dur", "ssd", "hdd", "emmc"]),
    ("screen_size", ["taille ecran", "taille de l ecran", "ecran", "screen", "afficheur", "display"]),
    ("resolution", ["resolution", "résolution", "norme hd"]),
    ("refresh_rate", ["rafraichissement", "rafraîchissement", "refresh", "hz"]),
    ("color", ["couleur", "color"]),
    ("capacity", ["capacite", "capacité", "volume", "contenance", "litre"]),
    ("power", ["puissance", "watt", "alimentation", "va"]),
    ("connectivity", ["connectivite", "connectivité", "wifi", "bluetooth", "interface", "connecteur", "usb", "hdmi"]),
    ("network", ["reseau", "réseau", "4g", "5g", "lte", "sim"]),
    ("dimensions", ["dimension", "longueur", "largeur", "hauteur", "profondeur"]),
    ("weight", ["poids", "weight"]),
    ("battery", ["batterie", "battery", "autonomie"]),
    ("energy", ["energie", "énergie", "energetique", "énergétique"]),
    ("os", ["systeme d exploitation", "système d exploitation", "windows", "android", "ios", "os"]),
    ("printer_consumable", ["consommable", "cartouche", "toner", "imprimante", "pages"]),
    ("pack_bundle", ["pack", "bundle", "nombre de pieces", "nombre de pièces", "contenu"]),
    ("warranty", ["garantie", "warranty"]),
    ("material", ["matiere", "matière", "material"]),
]

UNIT_PATTERNS = {
    "ram": re.compile(r"(?<!\d)(?:ram\s*)?(\d{1,3})\s*(?:go|gb|giga|gigas)(?!\w)", re.I),
    "storage": re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(to|tb|go|gb)\b", re.I),
    "screen_size": re.compile(r"(\d{2}(?:[.,]\d)?)\s*(?:\"|pouces?|inch|inches|\bpo\b)", re.I),
    "refresh_rate": re.compile(r"(\d{2,4})\s*hz\b", re.I),
    "capacity_l": re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:l|litres?|ltr)\b", re.I),
    "weight_kg": re.compile(r"(\d+(?:[.,]\d+)?)\s*kg\b", re.I),
    "power_w": re.compile(r"(\d{2,5})\s*w\b", re.I),
    "network": re.compile(r"\b(2g|3g|4g|5g|lte|wifi\s*6|wifi\s*7|wi-fi\s*6|wi-fi\s*7)\b", re.I),
    "pack_count": re.compile(r"\b(?:pack|lot|set)\s*(?:de\s*)?(\d{1,3})\b|\b(\d{1,3})\s*(?:pieces|pièces|pcs)\b", re.I),
}

COMPACT_MODEL_RE = re.compile(
    r"\b(?=[A-Z0-9-]{5,}\b)(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z]{1,8}[A-Z0-9]*-?[A-Z0-9-]*\b"
)
PHONE_LINE_RES = [
    re.compile(r"\bIPHONE\s+(\d{1,2}(?:\s*(?:PRO MAX|PRO|PLUS|MINI))?)\b", re.I),
    re.compile(r"\bGALAXY\s+([ASMZF]\d{1,3}[A-Z0-9]*)\b", re.I),
    re.compile(r"\bREDMI\s+(NOTE\s+\d{1,2}[A-Z0-9 ]*|\d{1,2}[A-Z0-9 ]*)\b", re.I),
    re.compile(r"\bPOCO\s+([A-Z]\d{1,3}[A-Z0-9 ]*)\b", re.I),
]
COMPUTER_LINE_RES = [
    re.compile(
        r"\b(IDEAPAD|THINKPAD|VIVOBOOK|ZENBOOK|EXPERTBOOK|LATITUDE|OPTIPLEX|PAVILION|ELITEBOOK|PROBOOK|NITRO|ASPIRE|PREDATOR|KATANA|CYBORG|MODERN|MACBOOK\s+AIR|MACBOOK\s+PRO)\s*([A-Z0-9-]{0,12})\b",
        re.I,
    ),
]
GENERIC_MODEL_PREFIXES = {
    "CAPACITE",
    "PUISSANCE",
    "GARANTIE",
    "ECRAN",
    "RESOLUTION",
    "TAILLE",
    "COULEUR",
    "POIDS",
    "DIMENSIONS",
    "CONNECTIVITE",
    "FREQUENCE",
    "TYPE",
    "NOMBRE",
    "MEMOIRE",
    "STOCKAGE",
    "PROCESSEUR",
    "CARTE",
    "AIR",
    "SMART",
    "BLUETOOTH",
    "WINDOWS",
    "ANDROID",
}


def load_rows(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("products", "items", "data", "results"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    return []


def fix_mojibake(value):
    if not isinstance(value, str):
        value = str(value or "")
    if "Ã" in value or "Â" in value or "â" in value:
        try:
            repaired = value.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
            if repaired and len(repaired) >= len(value) * 0.5:
                return repaired
        except Exception:
            pass
    return value


def norm(value):
    value = fix_mojibake(str(value or ""))
    value = html.unescape(value).replace("\u00a0", " ")
    value = re.sub(r"<[^>]+>", " ", value)
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.lower().replace("&", " and ")
    value = re.sub(r"[^a-z0-9+./\- ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def nice(value):
    value = fix_mojibake(str(value or ""))
    value = html.unescape(re.sub(r"<[^>]+>", " ", value))
    return re.sub(r"\s+", " ", value).strip()


def flatten(obj):
    out = []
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
            out.append((path, str(value).strip()))
    return out


def keyvals(flat, keys):
    return [(path, value) for path, value in flat if path.split(".")[-1] in keys]


def first(flat, keys):
    values = keyvals(flat, keys)
    return values[0] if values else ("", "")


def slug_from_url(url):
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlparse(str(url))
        low_path = parsed.path.lower()
        if any(hint in low_path for hint in LISTING_HINTS):
            segments = [segment for segment in parsed.path.split("/") if segment]
            if len(segments) <= 2:
                return ""
        segments = [segment for segment in parsed.path.split("/") if segment]
        if not segments:
            return ""
        slug = urllib.parse.unquote(segments[-1])
        slug = re.sub(r"\.(html?|php|aspx)$", "", slug, flags=re.I)
        slug = re.sub(r"[-_]+", " ", slug)
        return re.sub(r"\b\d{3,}$", "", slug).strip()
    except Exception:
        return ""


def title_from(flat):
    path, value = first(flat, TITLE_KEYS)
    if value:
        return path, nice(value), "field"
    url_path, url = first(flat, URL_KEYS)
    slug = slug_from_url(url)
    if slug:
        return url_path, nice(slug), "slug"
    return "", "", "missing"


def brand_from(flat, normalized_title):
    for path, value in keyvals(flat, BRAND_KEYS):
        candidate = norm(value)
        if candidate and candidate not in {"non", "oui", "0", "1"}:
            return path, candidate, "field"
    for path, value in flat:
        normalized_path = norm(path)
        if "marque" in normalized_path or normalized_path.endswith("brand") or "fabricant" in normalized_path:
            candidate = norm(value)
            if candidate and candidate not in {"non", "oui", "0", "1"}:
                return path, candidate, "spec"
    tokens = normalized_title.split()
    for candidate in [" ".join(tokens[:2]), tokens[0] if tokens else ""]:
        if candidate in BRAND_PHRASES or candidate in BRAND_WORDS or candidate.replace("-", "") in BRAND_WORDS:
            return "title_prefix", candidate, "title"
    for token in tokens[:10]:
        if token in BRAND_WORDS or token.replace("-", "") in BRAND_WORDS:
            return "title_token", token, "title"
    return "", "", "missing"


def id_norm(value):
    return re.sub(r"\s+", "", norm(value).upper()).strip("-_/.,")


def id_strength(value, family):
    if not value or value.lower() in GENERIC_BAD_IDS:
        return "bad"
    if family == "barcode":
        return "strong_barcode" if re.fullmatch(r"\d{8,14}", value) else "weak_barcode"
    if len(value) < 4:
        return "bad"
    if re.fullmatch(r"\d{1,5}", value):
        return "collision_prone_numeric"
    if re.fullmatch(r"[A-Z]{1,3}\d{1,4}", value) and len(value) <= 6:
        return "collision_prone_short_model"
    if re.search(r"[A-Z]", value) and re.search(r"\d", value) and len(value) >= 6:
        return "strong_model_like"
    if len(value) >= 8:
        return "medium_long_text"
    return "medium"


def identifiers(flat):
    out = []
    for family, keys in (("barcode", BARCODE_KEYS), ("sku", SKU_KEYS), ("local_id", LOCAL_ID_KEYS)):
        for path, raw in keyvals(flat, keys):
            value = id_norm(raw)
            strength = id_strength(value, family if family != "local_id" else "sku")
            if value:
                out.append(
                    {
                        "family": family,
                        "path": path,
                        "raw": nice(raw),
                        "norm": value,
                        "strength": strength,
                    }
                )
    return out


def spec_items(flat):
    items = []
    for path, value in flat:
        last = path.split(".")[-1]
        normalized_path = norm(path)
        in_container = any(hint.lower() in path.lower() for hint in SPEC_CONTAINER_HINTS)
        looks_like_spec = any(
            hint in normalized_path
            for hint in [
                "marque",
                "modele",
                "reference",
                "processeur",
                "ram",
                "memoire",
                "stockage",
                "couleur",
                "garantie",
                "taille",
                "ecran",
                "capacite",
                "puissance",
                "resolution",
                "poids",
                "dimension",
                "connectivite",
                "carte graphique",
                "batterie",
                "energie",
                "gtin",
                "ean",
                "format",
                "matiere",
                "type",
                "sim",
                "reseau",
                "frequence",
            ]
        )
        if in_container or (
            last not in TITLE_KEYS | URL_KEYS | PRICE_KEYS | STOCK_KEYS | DESC_KEYS and looks_like_spec
        ):
            items.append((path, nice(value)))
    return items


def spec_category(path):
    normalized_path = norm(path)
    for category, keys in SPEC_CATEGORY_RULES:
        if any(key in normalized_path for key in keys):
            return category
    return "unmapped"


def product_text(flat, title, brand, specs):
    parts = [title, brand]
    parts += [nice(value) for _, value in keyvals(flat, DESC_KEYS)[:5]]
    parts += [value for _, value in specs[:60]]
    parts.append(slug_from_url(first(flat, URL_KEYS)[1]))
    return norm(" ".join(parts))


def extract_units(text):
    facts = {}
    for key, pattern in UNIT_PATTERNS.items():
        values = []
        for match in pattern.findall(text):
            if isinstance(match, tuple):
                values += [item for item in match if item]
            else:
                values.append(match)
        if values:
            facts[key] = sorted(set(str(value).lower().replace(",", ".") for value in values))[:6]
    return facts


def extract_models(text):
    upper_text = text.upper()
    tokens = []
    for match in COMPACT_MODEL_RE.findall(upper_text):
        candidate = match.strip("-")
        if len(candidate) < 5:
            continue
        if any(candidate.startswith(prefix) for prefix in GENERIC_MODEL_PREFIXES):
            continue
        if re.fullmatch(r"\d+(GO|GB|TO|TB|W|HZ|L|KG)", candidate):
            continue
        tokens.append(candidate)
    for pattern in PHONE_LINE_RES:
        for match in pattern.findall(text):
            value = match if isinstance(match, str) else " ".join(match)
            tokens.append(norm(value).upper())
    for pattern in COMPUTER_LINE_RES:
        for match in pattern.findall(text):
            value = " ".join([item for item in match if item]) if isinstance(match, tuple) else match
            if len(norm(value)) >= 4:
                tokens.append(norm(value).upper())
    clean = []
    for token in tokens:
        token = re.sub(r"\s+", " ", token).strip()
        if len(token) >= 4 and not token.isdigit():
            clean.append(token)
    return sorted(set(clean))[:12]


def title_fingerprint(normalized_title):
    tokens = [word for word in normalized_title.split() if len(word) > 1 and word not in STOP_WORDS]
    return " ".join(sorted(tokens)) if len(tokens) >= 3 else ""


def token_set(normalized_title):
    return {word for word in normalized_title.split() if len(word) > 1 and word not in STOP_WORDS}


def jaccard(left, right):
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def product_key(shop, flat, row_index):
    url = first(flat, URL_KEYS)[1]
    if url:
        return "url:" + norm(url)
    title = title_from(flat)[1]
    good_ids = [
        item["norm"]
        for item in identifiers(flat)
        if item["family"] != "local_id"
        and item["strength"] in {"strong_barcode", "strong_model_like", "medium_long_text", "medium"}
    ]
    if title and good_ids:
        digest = hashlib.sha1((shop + "|" + good_ids[0] + "|" + norm(title)).encode()).hexdigest()[:24]
        return "idtitle:" + digest
    return "row:" + str(row_index)


def group_pair_count(groups, products, max_group=250):
    pairset = set()
    skipped = 0
    group_count = 0
    examples = []
    shop_pair_counts = Counter()
    for key, ids in groups.items():
        by_shop = defaultdict(list)
        for product_id in ids:
            by_shop[products[product_id]["shop"]].append(product_id)
        if len(by_shop) < 2:
            continue
        product_count = sum(len(values) for values in by_shop.values())
        if product_count > max_group:
            skipped += 1
            continue
        group_count += 1
        shops = list(by_shop.keys())
        for left_index in range(len(shops)):
            for right_index in range(left_index + 1, len(shops)):
                left_shop = shops[left_index]
                right_shop = shops[right_index]
                for left in by_shop[left_shop]:
                    for right in by_shop[right_shop]:
                        pair = (left, right) if left < right else (right, left)
                        pairset.add(pair)
                        shop_pair_counts[tuple(sorted((left_shop, right_shop)))] += 1
        if len(examples) < 8:
            examples.append(
                {
                    "key": str(key),
                    "shops": sorted(by_shop.keys()),
                    "products": product_count,
                    "sample_titles": [products[item]["title"][:130] for item in ids[:5]],
                }
            )
    return (
        {
            "groups": group_count,
            "unique_pairs": len(pairset),
            "skipped_huge_groups": skipped,
            "top_shop_pairs": [
                {"shop_a": left, "shop_b": right, "pairs": count}
                for (left, right), count in shop_pair_counts.most_common(20)
            ],
            "examples": examples,
        },
        pairset,
    )


def analyze():
    products = []
    shop_contracts = []
    duplicate_analysis = Counter()
    duplicate_examples = []
    raw_total = 0

    for shop_dir in sorted(path for path in RETAIL.iterdir() if path.is_dir()):
        shop = shop_dir.name
        rows = load_rows(shop_dir / "products_detailed.json")
        raw_total += len(rows)
        groups = defaultdict(list)

        for row_index, row in enumerate(rows):
            flat = flatten(row)
            groups[product_key(shop, flat, row_index)].append((row_index, row, flat))

        contract = Counter()
        contract["shop"] = shop
        contract["raw_rows"] = len(rows)
        contract["canonical_after_merge"] = len(groups)
        contract["merged_duplicate_rows"] = len(rows) - len(groups)
        mapper_paths = defaultdict(Counter)
        contract_samples = defaultdict(list)

        for group_key, items in groups.items():
            best = None
            best_score = -1
            group_titles = []
            group_ids = []
            for row_index, row, flat in items:
                title_path, title, title_source = title_from(flat)
                normalized_title = norm(title)
                brand_path, brand, brand_source = brand_from(flat, normalized_title)
                specs = spec_items(flat)
                ids = identifiers(flat)
                text = product_text(flat, title, brand, specs)
                score = (
                    len(text)
                    + 30 * bool(title)
                    + 20 * bool(brand)
                    + 20
                    * len(
                        [
                            item
                            for item in ids
                            if item["family"] != "local_id" and item["strength"] != "bad"
                        ]
                    )
                    + 5 * len(specs)
                )
                if title:
                    group_titles.append(normalized_title)
                group_ids += [
                    item["norm"]
                    for item in ids
                    if item["family"] != "local_id" and item["strength"] != "bad"
                ]
                if score > best_score:
                    best_score = score
                    best = (
                        row_index,
                        row,
                        flat,
                        title_path,
                        title,
                        title_source,
                        brand_path,
                        brand,
                        brand_source,
                        specs,
                        ids,
                        text,
                    )

            if len(items) > 1:
                unique_titles = {title for title in group_titles if title}
                unique_ids = set(group_ids)
                if len(unique_titles) <= 1 and len(unique_ids) <= 1:
                    duplicate_analysis["safe_same_identity"] += len(items) - 1
                elif not unique_titles or not unique_ids:
                    duplicate_analysis["mixed_sparse_duplicate"] += len(items) - 1
                else:
                    duplicate_analysis["conflicting_duplicate_needs_merge_logic"] += len(items) - 1
                    if len(duplicate_examples) < 15:
                        duplicate_examples.append(
                            {
                                "shop": shop,
                                "group_key": group_key[:90],
                                "rows": len(items),
                                "titles": list(unique_titles)[:5],
                                "ids": list(unique_ids)[:8],
                            }
                        )

            (
                row_index,
                row,
                flat,
                title_path,
                title,
                title_source,
                brand_path,
                brand,
                brand_source,
                specs,
                ids,
                text,
            ) = best
            normalized_title = norm(title)
            url = first(flat, URL_KEYS)[1]

            for name, keys in (
                ("title", TITLE_KEYS),
                ("url", URL_KEYS),
                ("brand", BRAND_KEYS),
                ("sku", SKU_KEYS),
                ("barcode", BARCODE_KEYS),
                ("price", PRICE_KEYS),
                ("stock", STOCK_KEYS),
                ("description", DESC_KEYS),
            ):
                for path, _ in keyvals(flat, keys)[:3]:
                    mapper_paths[name][path] += 1
            for path, _ in specs[:10]:
                mapper_paths["spec"][path] += 1

            units = extract_units(text)
            models = extract_models(text)
            good_ids = [
                item
                for item in ids
                if item["family"] != "local_id"
                and item["strength"] in {"strong_barcode", "strong_model_like", "medium_long_text", "medium"}
            ]
            risky_ids = [
                item
                for item in ids
                if item["family"] != "local_id" and item["strength"].startswith("collision_prone")
            ]
            non_product = any(hint in text for hint in ERROR_HINTS) or (
                url and any(hint in str(url).lower() for hint in LISTING_HINTS) and not title
            )

            if non_product:
                route = "non_product_or_error"
            elif good_ids and (brand or models or len(normalized_title.split()) >= 4):
                route = "identity_evidence_ready"
            elif models and len(normalized_title.split()) >= 3:
                route = "model_evidence_ready"
            elif len(text) >= 60:
                route = "embedding_search_ready"
            else:
                route = "ai_profile_first"

            ai_profile_needed = (not brand) or len(specs) < 2 or title_source == "slug" or bool(non_product) or not models

            contract["route_" + route] += 1
            contract["title_" + title_source] += 1
            contract["brand_" + brand_source] += 1
            if good_ids:
                contract["has_good_identifier"] += 1
            if risky_ids:
                contract["has_risky_identifier"] += 1
            if models:
                contract["has_model_tokens"] += 1
            if units:
                contract["has_unit_facts"] += 1
            if specs:
                contract["has_specs"] += 1
            if keyvals(flat, DESC_KEYS):
                contract["has_description"] += 1
            if ai_profile_needed and not non_product:
                contract["needs_ai_profile"] += 1
            if route in {"model_evidence_ready", "embedding_search_ready"}:
                contract["needs_embedding_or_lsh"] += 1
            for path, _ in specs:
                contract["spec_category_" + spec_category(path)] += 1

            if len(contract_samples[route]) < 2:
                contract_samples[route].append(
                    {
                        "title": title[:160],
                        "brand": brand,
                        "title_source": title_source,
                        "brand_source": brand_source,
                        "ids": good_ids[:3],
                        "risky_ids": risky_ids[:3],
                        "models": models[:6],
                        "units": units,
                        "url": url,
                    }
                )

            products.append(
                {
                    "idx": len(products),
                    "shop": shop,
                    "title": title,
                    "nt": normalized_title,
                    "tokens": token_set(normalized_title),
                    "title_fp": title_fingerprint(normalized_title),
                    "brand": brand,
                    "brand_source": brand_source,
                    "url": url,
                    "ids": good_ids,
                    "risky_ids": risky_ids,
                    "models": models,
                    "units": units,
                    "spec_count": len(specs),
                    "text_len": len(text),
                    "route": route,
                    "ai_profile_needed": ai_profile_needed,
                    "non_product": non_product,
                }
            )

        contract["samples"] = dict(contract_samples)
        contract["mapper_paths"] = {key: value.most_common(5) for key, value in mapper_paths.items()}
        canonical_count = max(1, contract["canonical_after_merge"])
        quality = (
            (contract["has_good_identifier"] / canonical_count) * 0.25
            + (1 - contract.get("title_missing", 0) / canonical_count) * 0.15
            + (1 - contract.get("brand_missing", 0) / canonical_count) * 0.15
            + (contract["has_model_tokens"] / canonical_count) * 0.15
            + (contract["has_specs"] / canonical_count) * 0.10
            + (1 - contract["needs_ai_profile"] / canonical_count) * 0.10
            + (1 - min(1, contract["route_non_product_or_error"] / canonical_count)) * 0.10
        )
        contract["normalization_complexity"] = (
            "high"
            if quality < 0.62 or contract["needs_ai_profile"] / canonical_count > 0.65
            else ("medium" if quality < 0.78 or contract["needs_ai_profile"] / canonical_count > 0.35 else "low")
        )
        shop_contracts.append(dict(contract))

    indexes = defaultdict(lambda: defaultdict(list))
    for product in products:
        product_id = product["idx"]
        for item in product["ids"]:
            if item["family"] == "barcode" and item["strength"] == "strong_barcode":
                indexes["barcode"][item["norm"]].append(product_id)
            elif item["family"] == "sku":
                indexes["sku_good"][item["norm"]].append(product_id)
        for item in product["risky_ids"]:
            indexes["sku_risky"][item["norm"]].append(product_id)
        if product["title_fp"]:
            indexes["exact_title_fp"][product["title_fp"]].append(product_id)
        for model in product["models"]:
            indexes["model_token"][model].append(product_id)
            if product["brand"]:
                indexes["brand_model"][(product["brand"], model)].append(product_id)

    identifier_rows, identifier_risk_counts, identifier_examples = analyze_identifier_risks(indexes, products)
    write_identifier_risks(identifier_rows)

    same_sku_groups = analyze_same_sku(indexes["sku_good"], products)
    same_title_diff_sku = analyze_same_title_diff_sku(indexes["exact_title_fp"], products)
    brand_model_diff = analyze_brand_model_diff(indexes["brand_model"], products)

    channel_results = {}
    channel_sets = {}
    for channel, max_group in (
        ("barcode", 500),
        ("sku_good", 300),
        ("exact_title_fp", 250),
        ("brand_model", 120),
        ("model_token", 80),
    ):
        result, pairs = group_pair_count(indexes[channel], products, max_group=max_group)
        channel_results[channel] = result
        channel_sets[channel] = pairs

    union_pairs = set()
    for pairs in channel_sets.values():
        union_pairs |= pairs
    shop_pair_union = Counter()
    for left, right in union_pairs:
        shop_pair_union[tuple(sorted((products[left]["shop"], products[right]["shop"])))] += 1

    route_counts = Counter(product["route"] for product in products)
    complexity_counts = Counter(contract["normalization_complexity"] for contract in shop_contracts)
    unit_fact_counts = Counter()
    for product in products:
        for key in product["units"]:
            unit_fact_counts[key] += 1
    spec_category_counts = Counter()
    for contract in shop_contracts:
        for key, value in contract.items():
            if isinstance(key, str) and key.startswith("spec_category_"):
                spec_category_counts[key.replace("spec_category_", "")] += value

    result = {
        "scope": "retail only; categories ignored as match gates",
        "raw_total": raw_total,
        "canonical_products_after_merge": len(products),
        "duplicate_analysis": dict(duplicate_analysis),
        "duplicate_conflict_examples": duplicate_examples,
        "route_counts": dict(route_counts),
        "shop_complexity_counts": dict(complexity_counts),
        "quality_counts": {
            "brand_missing": sum(1 for product in products if not product["brand"]),
            "model_missing": sum(1 for product in products if not product["models"]),
            "no_good_identifier": sum(1 for product in products if not product["ids"]),
            "needs_ai_profile": sum(
                1 for product in products if product["ai_profile_needed"] and not product["non_product"]
            ),
        },
        "identifier_risk_counts": dict(identifier_risk_counts),
        "identifier_examples": {key: value for key, value in identifier_examples.items()},
        "candidate_channels": channel_results,
        "union_candidate_pairs": len(union_pairs),
        "union_candidate_pairs_top_shop_pairs": [
            {"shop_a": left, "shop_b": right, "pairs": count}
            for (left, right), count in shop_pair_union.most_common(30)
        ],
        "evidence_scenarios": {
            "same_sku_groups_total": len(same_sku_groups),
            "same_sku_label_counts": dict(Counter(group["label"] for group in same_sku_groups)),
            "same_sku_examples": same_sku_groups[:20],
            "same_title_different_sku_total": len(same_title_diff_sku),
            "same_title_different_sku_examples": same_title_diff_sku[:20],
            "same_brand_model_different_sku_title_total": len(brand_model_diff),
            "same_brand_model_different_sku_title_examples": brand_model_diff[:25],
        },
        "spec_category_counts": dict(spec_category_counts.most_common()),
        "unit_fact_product_counts": dict(unit_fact_counts.most_common()),
        "shop_contracts": shop_contracts,
        "recommended_professional_pipeline": {
            "phase_0_ingest": "merge-aware URL dedupe, repair mojibake, rescue titles from slugs, filter non-product pages into audit table",
            "phase_1_ai_profile": "run AI product profile for weak/missing brand/model/spec rows before candidate generation; store canonical brand, product kind, model, variant facts, package facts, confidence",
            "phase_2_candidate_generation": "no categories; combine validated IDs, exact title fingerprint, brand+model, refined model token, rare token LSH, and embeddings ANN",
            "phase_3_pair_judgement": "deterministic accept only with strong corroborated evidence; AI adjudicates uncertain candidates and conflicting evidence",
            "phase_4_graph": "separate exact sellable product clusters from family groups and accessory/compatibility relations",
            "phase_5_incremental": "persist product_hash, pair_hash, AI profile hash, AI judgement hash, and human labels; future runs only process new/changed records/pairs",
        },
    }

    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_shop_contracts(shop_contracts)
    write_pair_channels(channel_results, union_pairs, shop_pair_union)
    write_markdown(result, raw_total, products, unit_fact_counts, shop_contracts, channel_results, union_pairs)
    print("wrote", OUT_JSON)
    print("wrote", OUT_MD)
    print("wrote", OUT_CONTRACT)
    print("wrote", OUT_PAIR)
    print("wrote", OUT_RISK)
    print("raw", raw_total, "canonical", len(products), "routes", dict(route_counts), "union_pairs", len(union_pairs))
    print("complexity", dict(complexity_counts))
    print("id risks", dict(identifier_risk_counts))
    print("evidence scenarios", len(same_sku_groups), len(same_title_diff_sku), len(brand_model_diff))


def analyze_identifier_risks(indexes, products):
    rows = []
    risk_counts = Counter()
    examples = defaultdict(list)
    order = {
        "collision_or_local_id_risk": 0,
        "do_not_use_alone_collision_prone": 1,
        "ai_required_identifier_candidate": 2,
        "strong_identifier_candidate": 3,
        "barcode_exact_candidate": 4,
    }
    for channel in ("barcode", "sku_good", "sku_risky"):
        for value, product_ids in indexes[channel].items():
            shops = defaultdict(list)
            for product_id in product_ids:
                shops[products[product_id]["shop"]].append(product_id)
            if len(shops) < 2:
                continue
            brands = Counter(products[product_id]["brand"] or "missing" for product_id in product_ids)
            model_union = {model for product_id in product_ids for model in products[product_id]["models"]}
            similarities = []
            for left, right in itertools.combinations(product_ids[:30], 2):
                if products[left]["shop"] != products[right]["shop"]:
                    similarities.append(jaccard(products[left]["tokens"], products[right]["tokens"]))
            median_similarity = round(statistics.median(similarities), 3) if similarities else 0
            if channel == "barcode":
                risk = "barcode_exact_candidate"
            elif channel == "sku_risky":
                risk = "do_not_use_alone_collision_prone"
            elif len(brands) > 3 and median_similarity < 0.25:
                risk = "collision_or_local_id_risk"
            elif median_similarity >= 0.5 or (len(brands) <= 2 and model_union):
                risk = "strong_identifier_candidate"
            else:
                risk = "ai_required_identifier_candidate"
            risk_counts[risk] += 1
            row = {
                "channel": channel,
                "value": value,
                "risk": risk,
                "shop_count": len(shops),
                "product_count": len(product_ids),
                "brand_count": len(brands),
                "brands": " | ".join(f"{key}:{count}" for key, count in brands.most_common(6)),
                "model_count": len(model_union),
                "median_title_jaccard": median_similarity,
                "shops": " | ".join(sorted(shops.keys())),
                "sample_titles": " || ".join(
                    products[product_id]["shop"] + ": " + products[product_id]["title"][:100]
                    for product_id in product_ids[:6]
                ),
            }
            rows.append(row)
            if len(examples[risk]) < 8:
                examples[risk].append(row)
    rows.sort(key=lambda row: (order.get(row["risk"], 9), -row["shop_count"], -row["product_count"]))
    return rows, risk_counts, examples


def write_identifier_risks(rows):
    fields = [
        "channel",
        "value",
        "risk",
        "shop_count",
        "product_count",
        "brand_count",
        "brands",
        "model_count",
        "median_title_jaccard",
        "shops",
        "sample_titles",
    ]
    with OUT_RISK.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_same_sku(sku_index, products):
    groups = []
    for value, product_ids in sku_index.items():
        if len({products[product_id]["shop"] for product_id in product_ids}) < 2:
            continue
        model_sets = {
            tuple(sorted(products[product_id]["models"])) for product_id in product_ids if products[product_id]["models"]
        }
        brands = {products[product_id]["brand"] for product_id in product_ids if products[product_id]["brand"]}
        similarities = []
        for left, right in itertools.combinations(product_ids[:30], 2):
            if products[left]["shop"] != products[right]["shop"]:
                similarities.append(jaccard(products[left]["tokens"], products[right]["tokens"]))
        median_similarity = statistics.median(similarities) if similarities else 0
        label = (
            "same_sku_clean"
            if median_similarity >= 0.5 and len(brands) <= 2
            else ("same_sku_needs_ai_title_messy" if median_similarity < 0.35 else "same_sku_review")
        )
        if len(model_sets) > 1:
            label += "_model_tokens_differ"
        groups.append(
            {
                "value": value,
                "shops": len({products[product_id]["shop"] for product_id in product_ids}),
                "products": len(product_ids),
                "brands": list(brands)[:8],
                "model_set_count": len(model_sets),
                "median_title_similarity": round(median_similarity, 3),
                "label": label,
                "sample_titles": [
                    products[product_id]["shop"] + ": " + products[product_id]["title"][:130]
                    for product_id in product_ids[:6]
                ],
            }
        )
    return groups


def analyze_same_title_diff_sku(title_index, products):
    groups = []
    for fingerprint, product_ids in title_index.items():
        shops = {products[product_id]["shop"] for product_id in product_ids}
        if len(shops) < 2:
            continue
        sku_values = {
            item["norm"]
            for product_id in product_ids
            for item in products[product_id]["ids"]
            if item["family"] == "sku"
        }
        if len(sku_values) >= 2:
            groups.append(
                {
                    "fingerprint": fingerprint[:120],
                    "shops": len(shops),
                    "products": len(product_ids),
                    "sku_count": len(sku_values),
                    "brands": list({products[product_id]["brand"] for product_id in product_ids if products[product_id]["brand"]})[:8],
                    "sample_skus": list(sku_values)[:8],
                    "sample_titles": [
                        products[product_id]["shop"] + ": " + products[product_id]["title"][:130]
                        for product_id in product_ids[:6]
                    ],
                }
            )
    return groups


def analyze_brand_model_diff(brand_model_index, products):
    groups = []
    for (brand, model), product_ids in brand_model_index.items():
        shops = {products[product_id]["shop"] for product_id in product_ids}
        if len(shops) < 2 or len(product_ids) > 80:
            continue
        sku_values = {
            item["norm"]
            for product_id in product_ids
            for item in products[product_id]["ids"]
            if item["family"] == "sku"
        }
        fingerprints = {products[product_id]["title_fp"] for product_id in product_ids if products[product_id]["title_fp"]}
        if len(sku_values) >= 2 and len(fingerprints) >= 2:
            groups.append(
                {
                    "brand": brand,
                    "model": model,
                    "shops": len(shops),
                    "products": len(product_ids),
                    "sku_count": len(sku_values),
                    "title_fp_count": len(fingerprints),
                    "sample_skus": list(sku_values)[:8],
                    "sample_titles": [
                        products[product_id]["shop"] + ": " + products[product_id]["title"][:140]
                        for product_id in product_ids[:8]
                    ],
                }
            )
    return groups


def write_shop_contracts(shop_contracts):
    rows = []
    for contract in shop_contracts:
        canonical_count = max(1, contract["canonical_after_merge"])
        mapper = contract.get("mapper_paths", {})
        rows.append(
            {
                "shop": contract["shop"],
                "raw_rows": contract["raw_rows"],
                "canonical_after_merge": contract["canonical_after_merge"],
                "merged_duplicate_rows": contract["merged_duplicate_rows"],
                "normalization_complexity": contract["normalization_complexity"],
                "identity_evidence_ready": contract.get("route_identity_evidence_ready", 0),
                "model_evidence_ready": contract.get("route_model_evidence_ready", 0),
                "embedding_search_ready": contract.get("route_embedding_search_ready", 0),
                "ai_profile_first": contract.get("route_ai_profile_first", 0),
                "non_product_or_error": contract.get("route_non_product_or_error", 0),
                "needs_ai_profile": contract.get("needs_ai_profile", 0),
                "needs_ai_profile_pct": round(contract.get("needs_ai_profile", 0) / canonical_count, 3),
                "needs_embedding_or_lsh": contract.get("needs_embedding_or_lsh", 0),
                "has_good_identifier": contract.get("has_good_identifier", 0),
                "has_risky_identifier": contract.get("has_risky_identifier", 0),
                "has_model_tokens": contract.get("has_model_tokens", 0),
                "has_unit_facts": contract.get("has_unit_facts", 0),
                "has_specs": contract.get("has_specs", 0),
                "has_description": contract.get("has_description", 0),
                "title_paths": " ; ".join(f"{path}:{count}" for path, count in mapper.get("title", [])[:3]),
                "brand_paths": " ; ".join(f"{path}:{count}" for path, count in mapper.get("brand", [])[:3]),
                "sku_paths": " ; ".join(f"{path}:{count}" for path, count in mapper.get("sku", [])[:4]),
                "barcode_paths": " ; ".join(f"{path}:{count}" for path, count in mapper.get("barcode", [])[:3]),
                "spec_paths": " ; ".join(f"{path}:{count}" for path, count in mapper.get("spec", [])[:4]),
            }
        )
    with OUT_CONTRACT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_pair_channels(channel_results, union_pairs, shop_pair_union):
    with OUT_PAIR.open("w", encoding="utf-8", newline="") as handle:
        fields = ["channel", "groups", "unique_pairs", "skipped_huge_groups", "top_shop_pairs"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for channel, result in channel_results.items():
            writer.writerow(
                {
                    "channel": channel,
                    "groups": result["groups"],
                    "unique_pairs": result["unique_pairs"],
                    "skipped_huge_groups": result["skipped_huge_groups"],
                    "top_shop_pairs": " | ".join(
                        f"{pair['shop_a']} vs {pair['shop_b']}:{pair['pairs']}"
                        for pair in result["top_shop_pairs"][:10]
                    ),
                }
            )
        writer.writerow(
            {
                "channel": "union_all_above",
                "groups": "",
                "unique_pairs": len(union_pairs),
                "skipped_huge_groups": "",
                "top_shop_pairs": " | ".join(
                    f"{left} vs {right}:{count}"
                    for (left, right), count in shop_pair_union.most_common(20)
                ),
            }
        )


def write_markdown(result, raw_total, products, unit_fact_counts, shop_contracts, channel_results, union_pairs):
    lines = [
        "# Retail Deep Enough Study",
        "",
        "Scope: retail only. Category fields are ignored for matching gates; they can only be UI facets/audit metadata.",
        "",
        "## What The Data Says",
        f"- Raw rows: `{raw_total:,}`",
        f"- Canonical products after merge-aware URL/source dedupe: `{len(products):,}`",
        f"- Duplicate rows merged: `{raw_total - len(products):,}`",
    ]
    for key, value in result["duplicate_analysis"].items():
        lines.append(f"- Duplicate classification `{key}`: `{value:,}` rows")
    lines.append(
        "- Shop normalization complexity: "
        + ", ".join(f"{key}: `{value}`" for key, value in result["shop_complexity_counts"].items())
    )
    lines += ["", "## Product Routing"]
    for key, value in Counter(result["route_counts"]).most_common():
        lines.append(f"- `{key}`: `{value:,}`")
    quality = result["quality_counts"]
    lines.append(f"- Needs AI product profile before/alongside matching: `{quality['needs_ai_profile']:,}`")
    lines.append(f"- Missing normalized brand: `{quality['brand_missing']:,}`")
    lines.append(f"- Missing refined model tokens: `{quality['model_missing']:,}`")
    lines.append(f"- Missing good non-local identifier: `{quality['no_good_identifier']:,}`")
    lines += ["", "## Evidence Channels And Candidate Pair Scale"]
    for channel, channel_result in channel_results.items():
        lines.append(
            f"- `{channel}`: `{channel_result['groups']:,}` cross-shop groups, "
            f"`{channel_result['unique_pairs']:,}` unique candidate pairs, "
            f"skipped huge groups `{channel_result['skipped_huge_groups']}`"
        )
    lines.append(
        f"- Union of barcode + good SKU/reference + exact title + brand/model + refined model token: "
        f"`{len(union_pairs):,}` unique candidate pairs"
    )
    lines += ["", "## Why AI Is Needed"]
    lines.append("- Same SKU is useful, but not always clean:")
    for key, value in result["evidence_scenarios"]["same_sku_label_counts"].items():
        lines.append(f"  - `{key}`: `{value:,}` groups")
    lines.append(
        f"- Same normalized title but different SKU exists in "
        f"`{result['evidence_scenarios']['same_title_different_sku_total']:,}` cross-shop groups."
    )
    lines.append(
        f"- Same brand+model but different SKU and different title exists in "
        f"`{result['evidence_scenarios']['same_brand_model_different_sku_title_total']:,}` groups."
    )
    lines += ["", "## Identifier Risk"]
    for key, value in result["identifier_risk_counts"].items():
        lines.append(f"- `{key}`: `{value:,}` cross-shop identifier values")
    lines += ["", "## Spec/Variant Facts Present"]
    for key, value in unit_fact_counts.most_common():
        lines.append(f"- `{key}` appears on `{value:,}` canonical products")
    lines += ["", "## Top Shop Workloads"]
    for contract in sorted(
        shop_contracts,
        key=lambda item: (item["normalization_complexity"] != "high", -item.get("needs_ai_profile", 0)),
    )[:20]:
        lines.append(
            f"- `{contract['shop']}` complexity `{contract['normalization_complexity']}`: "
            f"canonical `{contract['canonical_after_merge']:,}`, "
            f"AI profile `{contract.get('needs_ai_profile', 0):,}`, "
            f"embedding/LSH `{contract.get('needs_embedding_or_lsh', 0):,}`, "
            f"non-product/error `{contract.get('route_non_product_or_error', 0):,}`"
        )
    lines += ["", "## Professional Matcher Contract"]
    for value in result["recommended_professional_pipeline"].values():
        lines.append(f"- {value}")
    lines += [
        "",
        "## Important Examples",
        "Same title/different SKU examples and same brand+model/different title+SKU examples are in `retail_deep_enough_study.json`; identifier risks are in `retail_deep_identifier_risks.csv`.",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    analyze()
