"""Attribute extraction (NLP-lite): model tokens, RAM/storage, CPU/GPU, screen, color, bundle..."""

import re

from .text import normalize_title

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

BUNDLE_MARKERS = {"avec", "offert", "offerte", "pack", "bundle", "cadeau", "gratuit"}

# Aftermarket ("adaptable") vs OEM ("original") is a real product distinction that title
# similarity cannot see: a 65W Lenovo charger sells at 179 TND as an original and 49 TND
# as an adaptable, and the two titles differ by one word. Tracked as a tri-state so the
# conflict only fires when one side is explicitly aftermarket and the other explicitly
# original -- neither marker present means unknown, not "original".
AFTERMARKET_MARKERS = {"adaptable", "adaptables", "compatible", "compatibles", "generique", "generiques", "equivalent"}
ORIGINAL_MARKERS = {"original", "originale", "originaux", "authentique", "oem", "genuine", "origine"}


def sourcing_of(tokens):
    """"aftermarket" | "original" | None for a normalized token sequence.

    Exposed separately so pair scoring can recover it from a title when reading a catalog
    cached before this attribute existed -- the catalog fingerprint keys on input file
    mtimes, not on extractor code, so old parquet files have no `sourcing` column.
    """
    is_aftermarket = any(t in AFTERMARKET_MARKERS for t in tokens)
    is_original = any(t in ORIGINAL_MARKERS for t in tokens)
    # A title claiming both ("chargeur original adaptable") is ambiguous, so record neither.
    if is_aftermarket == is_original:
        return None
    return "aftermarket" if is_aftermarket else "original"

TIER_TOKENS = {"air", "lite", "max", "mini", "plus", "pro", "se", "ultra"}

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
    "nitro",
    "omen",
    "pavilion",
    "predator",
    "prestige",
    "pulse",
    "raider",
    "redmi",
    "reno",
    "spark",
    "stealth",
    "sword",
    "tab",
    "thinkpad",
    "thinkbook",
    "tuf",
    "vector",
    "vivobook",
    "victus",
    "vostro",
    "yoga",
    "zenbook",
}

GPU_BOARD_TOKENS = {
    "aero",
    "amp",
    "armor",
    "dual",
    "eagle",
    "gaming",
    "hellhound",
    "inspire",
    "nitro",
    "phantom",
    "phoenix",
    "prime",
    "pulse",
    "shadow",
    "solo",
    "strix",
    "suprim",
    "tuf",
    "ventus",
    "windforce",
}

SIZE_MARKERS = {
    "xs": "xs",
    "s": "s",
    "small": "s",
    "m": "m",
    "medium": "m",
    "l": "l",
    "large": "l",
    "xl": "xl",
    "xxl": "xxl",
    "3xl": "3xl",
}

GENERIC_MODEL_TOKENS = {"4g", "5g", "wifi", "usb", "led", "ssd", "hdd", "uhd", "fhd", "qhd"}
UNIT_TOKEN_RE = re.compile(r"^\d+(?:go|to|gb|tb|hz|w|in|mah|mm|cm|kg|ml|l)$")
RAM_VALUES = {2, 3, 4, 6, 8, 12, 16, 24, 32, 36, 48, 64, 96, 128}

CPU_PATTERNS = [
    # "core" is matched but NOT captured. _first_group concatenates the capture groups, so
    # a capturing (core)? made the extracted identity depend on whether the shop wrote the
    # word: "Core i5-1235U" -> corei51235u, "i5-1235U" -> i51235u. cpu_conflict is a HARD
    # conflict, so the same chip written two ways rejected itself at confidence 0.05
    # before any paid tier saw the pair -- 5,354 such pairs at cosine >= 0.90 on the last
    # run. Same for the Ultra line: "Core Ultra 5 125U" vs "Ultra 5 125U".
    r"\b(?:core)?\s*(i[3579])[\s-]*(\d{4,5}[a-z]{0,2})\b",
    r"\b(?:core)?\s*(ultra)\s*([3579])\s*(\d{3,5}[a-z]{0,2})\b",
    r"\b(ryzen)\s*([3579])\s*(\d{3,5}[a-z]{0,3})\b",
    r"\b(celeron)\s*([a-z]?\d{3,5})\b",
    r"\b(pentium)\s*([a-z]?\d{3,5})\b",
    r"\b(intel)\s*(n\d{3,5})\b",
    r"\b(m[1-4])\s*(pro|max|ultra)?\b(?=.*apple|.*macbook)",
]

GPU_PATTERNS = [
    r"\b(rtx)\s*(\d{3,4})(?:\s*(ti|super))?\b",
    r"\b(gtx)\s*(\d{3,4})(?:\s*(ti|super))?\b",
    r"\b(mx)\s*(\d{3,4}[a-z]*)\b",
    r"\b(rx)\s*(\d{3,4}[a-z]*)\b",
    r"\b(arc)\s*([a-z]?\d{3,4}[a-z]*)\b",
]


def extract_attributes(title, specifications=None):
    raw_text = " ".join([str(title or ""), flatten_specs(specifications)])
    text = normalize_title(raw_text)
    tokens = text.split()

    model_tokens = _model_tokens(tokens)
    go_values = _go_memory_values(tokens)
    ram_gb = next((v for v in go_values if v in RAM_VALUES), None)
    storage_gb = next((v for v in reversed(go_values) if v >= 32 and v != ram_gb), None)
    storage_tb = _first_int(r"(\d{1,2})to\b", text)
    if storage_tb:
        storage_gb = storage_tb * 1024

    gpu = _first_group(GPU_PATTERNS, text)
    cpu = _first_group(CPU_PATTERNS, text)
    network = next((t for t in tokens if t in {"4g", "5g"}), None)
    gpu_board = sorted({t for t in tokens if t in GPU_BOARD_TOKENS}) if gpu else []
    refresh_rate_hz = _first_int(r"(\d{2,4})hz\b", text)
    resolution = _first_resolution(text)
    screen_in = _first_float(r"(\d{1,2}(?:\.\d)?)in\b", text)
    color = next((t for t in tokens if t in COLORS), None)
    bundle = any(t in BUNDLE_MARKERS for t in tokens)
    sourcing = sourcing_of(tokens)
    tiers = sorted(t for t in tokens if t in TIER_TOKENS)
    size_marker = _size_marker(tokens)
    pack_size = _pack_size(text)
    capacity_l = _first_int(r"(\d{2,4})\s*l(?:itres?)?\b", text)
    power_w = _first_int(r"(\d{3,5})w\b", text)
    btu = _first_int(r"(\d{4,5})\s*btu\b", text)
    ean_codes = sorted(set(re.findall(r"\b\d{12,14}\b", raw_text)))

    return {
        "model_tokens": sorted(model_tokens),
        "ram_gb": ram_gb,
        "storage_gb": storage_gb,
        "cpu": cpu,
        "gpu": gpu,
        "gpu_board": gpu_board,
        "network": network,
        "screen_in": screen_in,
        "refresh_rate_hz": refresh_rate_hz,
        "resolution": resolution,
        "color": color,
        "size_marker": size_marker,
        "bundle": bundle,
        "sourcing": sourcing,
        "tiers": tiers,
        "pack_size": pack_size,
        "capacity_l": capacity_l,
        "power_w": power_w,
        "btu": btu,
        "ean_codes": ean_codes,
    }


def _model_tokens(tokens):
    found = set()
    for index, token in enumerate(tokens):
        has_alpha = any(c.isalpha() for c in token)
        has_digit = any(c.isdigit() for c in token)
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
            found.add(token)
        # "galaxy 15", "thinkpad 14": number bound to a known series word
        if token.isdigit() and index > 0 and tokens[index - 1] in MODEL_CONTEXT_WORDS:
            found.add(f"{tokens[index - 1]}{token}")
    return found


def _go_memory_values(tokens):
    values = []
    for index, token in enumerate(tokens):
        match = re.match(r"^(\d{1,5})go$", token)
        if not match:
            continue
        if _is_gpu_memory(tokens, index):
            continue
        values.append(int(match.group(1)))
    return values


def _is_gpu_memory(tokens, index):
    previous = tokens[index - 1] if index > 0 else ""
    nxt = tokens[index + 1] if index + 1 < len(tokens) else ""
    return previous.startswith("gddr") or nxt.startswith("gddr") or nxt == "vram"


def _size_marker(tokens):
    markers = {SIZE_MARKERS[t] for t in tokens if t in SIZE_MARKERS}
    return markers.pop() if len(markers) == 1 else None


def _pack_size(text):
    match = re.search(r"\b(?:pack|paquet|lot)\s*(?:de)?\s*(\d{1,3})\b", text)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(\d{1,3})\s*(?:pieces|pcs|capsules|sachets)\b", text)
    return int(match.group(1)) if match else None


def _first_int(pattern, text):
    match = re.search(pattern, text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _first_float(pattern, text):
    match = re.search(pattern, text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _first_group(patterns, text):
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return "".join(group or "" for group in match.groups())
    return None


def _first_resolution(text):
    match = re.search(r"\b(\d{3,5})\s*x\s*(\d{3,5})\b", text)
    return f"{match.group(1)}x{match.group(2)}" if match else None


def flatten_specs(specifications):
    if not specifications:
        return ""
    parts = []
    for key, value in specifications.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = " ".join(str(v) for v in value)
        elif isinstance(value, dict):
            value = " ".join(f"{k} {v}" for k, v in value.items())
        parts.append(f"{key} {value}")
    return " ".join(parts)
