import re
import unicodedata
from collections import Counter


BRAND_ALIASES = {
    "hewlett packard": "hp",
    "hp inc": "hp",
    "microsoft corporation": "microsoft",
    "lg electronics": "lg",
    "jbl by harman": "jbl",
}

COLORS = {
    "argent",
    "beige",
    "blanc",
    "bleu",
    "gold",
    "gris",
    "jaune",
    "marron",
    "noir",
    "orange",
    "pink",
    "rose",
    "rouge",
    "silver",
    "vert",
    "violet",
    "white",
}

BUNDLE_MARKERS = {
    "avec",
    "offert",
    "offerte",
    "pack",
    "bundle",
    "cadeau",
    "gratuit",
    "souris",
}

MODEL_CONTEXT_WORDS = {
    "aspire",
    "bravo",
    "cyborg",
    "elitebook",
    "galaxy",
    "honor",
    "iphone",
    "ipad",
    "ideapad",
    "inspiron",
    "katana",
    "latitude",
    "legion",
    "loq",
    "modern",
    "note",
    "pavilion",
    "prestige",
    "pulse",
    "raider",
    "redmi",
    "reno",
    "stealth",
    "tab",
    "thinkpad",
    "thin",
    "vector",
    "vivobook",
    "victus",
    "vostro",
    "zenbook",
}

TIER_TOKENS = {
    "air",
    "lite",
    "max",
    "mini",
    "plus",
    "pro",
    "se",
    "ultra",
}

STOPWORDS = {
    "a",
    "avec",
    "de",
    "des",
    "du",
    "en",
    "et",
    "for",
    "gen",
    "generation",
    "gén",
    "la",
    "le",
    "les",
    "pour",
    "sans",
    "the",
    "un",
    "une",
}

UNIT_TOKEN_RE = re.compile(r"^\d+(?:go|to|gb|tb|hz|w)$")
GENERIC_MODEL_TOKENS = {"4g", "5g", "wifi", "usb", "led", "ssd", "hdd"}
RAM_VALUES = {2, 3, 4, 6, 8, 12, 16, 24, 32, 36, 48, 64, 96, 128}
GPU_BOARD_TOKENS = {
    "aero",
    "amp",
    "armor",
    "dual",
    "eagle",
    "hellhound",
    "inspire",
    "nitro",
    "phoenix",
    "prime",
    "pulse",
    "shadow",
    "solo",
    "suprim",
    "tuf",
    "ventus",
    "windforce",
}
GPU_BOARD_PHRASES = {
    ("gaming", "oc"): "gaming_oc",
    ("twin", "edge"): "twin_edge",
}
SIZE_MARKERS = {
    "l": "l",
    "large": "l",
    "m": "m",
    "medium": "m",
    "s": "s",
    "small": "s",
    "xl": "xl",
    "xs": "xs",
    "xxl": "xxl",
}


def strip_accents(value):
    return "".join(
        char
        for char in unicodedata.normalize("NFD", str(value or ""))
        if unicodedata.category(char) != "Mn"
    )


def normalize_text(value):
    text = strip_accents(value).lower()
    text = text.replace("&", " et ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_sku(value):
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def normalize_brand(value):
    brand = normalize_text(value)
    return BRAND_ALIASES.get(brand, brand)


def normalize_title(value):
    text = strip_accents(value).lower()
    text = re.sub(r"(\d+)\s*(gb|go)\b", r"\1go", text)
    text = re.sub(r"(\d+)\s*g\b", normalize_bare_g_unit, text)
    text = re.sub(r"(\d+)\s*(tb|to|t)\b", r"\1to", text)
    text = re.sub(r"(\d+)\s*(hz)\b", r"\1hz", text)
    text = re.sub(r"(\d+)\s*(w)\b", r"\1w", text)
    text = text.replace("&", " et ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_bare_g_unit(match):
    value = int(match.group(1))
    if value in {8, 12, 16, 24, 32, 64, 128, 256, 512, 1024}:
        return f"{value}go"
    return f"{value}g"


def title_tokens(value):
    return [
        token
        for token in normalize_title(value).split()
        if token and token not in STOPWORDS and len(token) > 1
    ]


def token_counter(value):
    return Counter(title_tokens(value))


def extract_attributes(title, specifications=None):
    raw_text = " ".join([str(title or ""), flatten_specs(specifications)])
    text = normalize_title(raw_text)
    tokens = text.split()
    model_tokens = set()
    raw_matches = {}

    for index, token in enumerate(tokens):
        has_alpha = any(char.isalpha() for char in token)
        has_digit = any(char.isdigit() for char in token)
        if (
            has_alpha
            and has_digit
            and token not in GENERIC_MODEL_TOKENS
            and not UNIT_TOKEN_RE.match(token)
            and (
                len(token) >= 4
                or re.match(r"^[a-z]{1,4}\d{1,4}[a-z]*$", token)
                or re.match(r"^\d{1,4}[a-z]{1,4}$", token)
            )
        ):
            model_tokens.add(token)
        if token.isdigit() and token not in {"5", "8", "12", "16", "24", "32", "64", "128", "256", "512", "1024"}:
            previous_token = tokens[index - 1] if index > 0 else ""
            next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
            if previous_token in MODEL_CONTEXT_WORDS or next_token in TIER_TOKENS:
                model_tokens.add(f"n{token}")
        if token.isdigit() and index > 0 and tokens[index - 1] in MODEL_CONTEXT_WORDS:
            model_tokens.add(f"{tokens[index - 1]}{token}")

    go_values = go_memory_values(tokens)
    ram_gb = next((value for value in go_values if value in RAM_VALUES), None)
    storage_gb = next((value for value in reversed(go_values) if value >= 32 and value != ram_gb), None)
    storage_tb = first_int(r"(\d{1,2})\s*to", text)
    if storage_tb:
        storage_gb = storage_tb * 1024
        raw_matches["storage_tb"] = f"{storage_tb}to"

    gpu = first_group(
        [
            r"\b(rtx)\s*(\d{3,4})(?:\s*(ti|super))?\b",
            r"\b(gtx)\s*(\d{3,4})(?:\s*(ti|super))?\b",
            r"\b(mx)\s*(\d{3,4}[a-z]*)\b",
            r"\b(rx)\s*(\d{3,4}[a-z]*)\b",
            r"\b(arc)\s*([a-z]?\d{3,4}[a-z]*)\b",
        ],
        text,
    )
    if gpu:
        raw_matches["gpu"] = gpu
    network = next((token for token in tokens if token in {"4g", "5g"}), None)
    gpu_board = extract_gpu_board(tokens) if gpu else []
    cpu = extract_cpu(text)
    if cpu:
        raw_matches["cpu"] = cpu
    refresh_rate_hz = first_int(r"(\d{2,4})\s*hz", text)
    if refresh_rate_hz:
        raw_matches["refresh_rate_hz"] = f"{refresh_rate_hz}hz"
    resolution = first_resolution(text)
    if resolution:
        raw_matches["resolution"] = resolution
    ean_codes = sorted(set(re.findall(r"\b\d{12,14}\b", normalize_text(raw_text))))
    if ean_codes:
        raw_matches["ean_codes"] = ",".join(ean_codes)
    storage_interface = extract_storage_interface(tokens)
    if storage_interface:
        raw_matches["storage_interface"] = storage_interface
    pack_size = extract_pack_size(text)
    if pack_size:
        raw_matches["pack_size"] = str(pack_size)

    screen_size = None
    screen_match = re.search(r"(\d{1,2}(?:\.\d)?)\s*(?:pouce|pouces|inch|[\"”])", text)
    if screen_match:
        screen_size = float(screen_match.group(1))
        raw_matches["screen_size"] = str(screen_size)

    color = next((token for token in tokens if token in COLORS), None)
    if color:
        raw_matches["color"] = color
    bundle = any(token in BUNDLE_MARKERS for token in tokens)
    tiers = sorted(token for token in tokens if token in TIER_TOKENS)
    size_marker = extract_size_marker(tokens)

    if ram_gb:
        raw_matches["ram_gb"] = str(ram_gb)
    if storage_gb:
        raw_matches["storage_gb"] = str(storage_gb)

    extraction_confidence = min(1.0, len(raw_matches) / 6.0)

    return {
        "model_tokens": sorted(model_tokens),
        "ram_gb": ram_gb,
        "storage_gb": storage_gb,
        "cpu": cpu,
        "gpu": gpu,
        "gpu_board": gpu_board,
        "network": network,
        "screen_size": screen_size,
        "refresh_rate_hz": refresh_rate_hz,
        "resolution": resolution,
        "ean_codes": ean_codes,
        "storage_interface": storage_interface,
        "pack_size": pack_size,
        "color": color,
        "size_marker": size_marker,
        "bundle": bundle,
        "tiers": tiers,
        "raw_attribute_matches": raw_matches,
        "extraction_confidence": round(extraction_confidence, 4),
    }


def flatten_specs(specifications):
    if not specifications:
        return ""
    parts = []
    for key, value in specifications.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = " ".join(str(item) for item in value)
        elif isinstance(value, dict):
            value = " ".join(f"{k} {v}" for k, v in value.items())
        parts.append(f"{key} {value}")
    return " ".join(parts)


def first_int(pattern, text):
    match = re.search(pattern, text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def first_group(patterns, text):
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return "".join(group or "" for group in match.groups())
    return None


def go_memory_values(tokens):
    values = []
    for index, token in enumerate(tokens):
        match = re.match(r"^(\d{1,5})go$", token)
        if not match or is_gpu_memory_token(tokens, index):
            continue
        values.append(int(match.group(1)))
    return values


def is_gpu_memory_token(tokens, index):
    previous = tokens[index - 1] if index > 0 else ""
    previous_2 = tokens[index - 2] if index > 1 else ""
    next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
    gpu_prefixes = {"arc", "gtx", "mx", "rtx", "rx"}
    if previous_2 in gpu_prefixes and previous.isdigit() and later_explicit_system_ram(tokens, index):
        return True
    return previous.startswith("gddr") or next_token.startswith("gddr") or next_token == "vram"


def extract_gpu_board(tokens):
    markers = {token for token in tokens if token in GPU_BOARD_TOKENS}
    for left, right in zip(tokens, tokens[1:]):
        marker = GPU_BOARD_PHRASES.get((left, right))
        if marker:
            markers.add(marker)
    return sorted(markers)


def extract_size_marker(tokens):
    markers = []
    for token in tokens:
        marker = SIZE_MARKERS.get(token)
        if marker:
            markers.append(marker)
    if len(set(markers)) == 1:
        return markers[0]
    return None


def extract_cpu(text):
    patterns = [
        r"\b(core)\s*(i[3579])\s*(\d{3,5}[a-z]{0,2})\b",
        r"\b(core)\s*([3579])\s*(\d{3,5}[a-z]{0,2})\b",
        r"\b(ryzen)\s*([3579])\s*(\d{3,5}[a-z]{0,3})\b",
        r"\b(celeron)\s*([a-z]?\d{3,5})\b",
        r"\b(intel)\s*(n\d{3,5})\b",
        r"\b(ultra)\s*([3579])\s*(\d{3,5}[a-z]{0,2})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return "".join(match.groups())
    return None


def first_resolution(text):
    match = re.search(r"\b(\d{3,5})\s*x\s*(\d{3,5})\b", text)
    if not match:
        return None
    return f"{match.group(1)}x{match.group(2)}"


def extract_storage_interface(tokens):
    joined = set(tokens)
    if "nvme" in joined:
        return "nvme"
    if "ssd" in joined:
        return "ssd"
    if "hdd" in joined:
        return "hdd"
    if "usb" in joined:
        return "usb"
    return None


def extract_pack_size(text):
    match = re.search(r"\b(?:pack|paquet)\s*(?:de)?\s*(\d{1,3})\b", text)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(\d{1,3})\s*(?:pieces|pcs|capsules)\b", text)
    return int(match.group(1)) if match else None


def later_explicit_system_ram(tokens, index):
    for offset in range(index + 1, min(index + 5, len(tokens))):
        match = re.match(r"^(\d{1,5})go$", tokens[offset])
        if not match or int(match.group(1)) not in RAM_VALUES:
            continue
        previous = tokens[offset - 1] if offset > 0 else ""
        next_token = tokens[offset + 1] if offset + 1 < len(tokens) else ""
        if previous in {"ram", "memoire"} or next_token in {"ram", "memoire"} or next_token.startswith("ddr"):
            return True
    return False


def product_text(product):
    parts = [
        product.get("title"),
        product.get("brand"),
        product.get("overview"),
        flatten_specs(product.get("specifications")),
        " ".join(product.get("model_tokens") or []),
        jsonish(product.get("variant_facts") or {}),
    ]
    return " ".join(str(part) for part in parts if part)


def jsonish(value):
    if not value:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{key} {item}" for key, item in sorted(value.items()))
    return str(value)
