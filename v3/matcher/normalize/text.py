"""Text repair and normalization primitives (French/Tunisian retail context)."""

import html
import re
import unicodedata

STOPWORDS = {
    "a",
    "au",
    "aux",
    "avec",
    "de",
    "des",
    "du",
    "en",
    "et",
    "for",
    "gen",
    "generation",
    "la",
    "le",
    "les",
    "of",
    "pour",
    "sans",
    "the",
    "un",
    "une",
}

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def fix_mojibake(value):
    """Repair the classic UTF-8-read-as-latin1 damage (RÃ©fÃ©rence -> Référence)."""
    value = str(value or "")
    if "Ã" in value or "Â" in value or "â€" in value:
        try:
            repaired = value.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
            if repaired and len(repaired) >= len(value) * 0.5:
                return repaired
        except Exception:
            pass
    return value


def clean_display(value):
    """Human-facing cleanup: mojibake, HTML tags/entities, whitespace."""
    value = fix_mojibake(str(value or ""))
    value = html.unescape(_TAG_RE.sub(" ", value))
    return _WS_RE.sub(" ", value).strip()


def strip_accents(value):
    return "".join(
        char for char in unicodedata.normalize("NFD", str(value or "")) if unicodedata.category(char) != "Mn"
    )


def normalize_text(value):
    text = strip_accents(fix_mojibake(value)).lower()
    text = text.replace("&", " et ")
    text = _NON_ALNUM_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def normalize_free_text(value):
    value = fix_mojibake(str(value or ""))
    value = html.unescape(value)
    value = strip_accents(value).lower()
    value = re.sub(r"[^a-z0-9./_-]+", " ", value)
    return _WS_RE.sub(" ", value).strip()


def normalize_sku(value):
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def normalize_title(value):
    """Normalize a product title: units unified (Go/GB->go, To/TB->to, Hz, W), accents stripped."""
    text = strip_accents(fix_mojibake(value)).lower()
    text = re.sub(r"(\d+)\s*(gb|go)\b", r"\1go", text)
    text = re.sub(r"(\d+)\s*g\b", _normalize_bare_g, text)
    text = re.sub(r"(\d+)\s*(tb|to|t)\b", r"\1to", text)
    text = re.sub(r"(\d+)\s*(hz)\b", r"\1hz", text)
    text = re.sub(r"(\d+)\s*(w)\b", r"\1w", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:pouces|pouce|inch|\")", r"\1in", text)
    text = text.replace("&", " et ")
    # Keep dots only between digits (decimal screen sizes like 15.6in), strip the rest.
    text = re.sub(r"[^a-z0-9.]+", " ", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return _WS_RE.sub(" ", text).strip()


def _normalize_bare_g(match):
    value = int(match.group(1))
    # Bare "8g" almost always means memory in this corpus; keep common capacities.
    if value in {8, 12, 16, 24, 32, 64, 128, 256, 512, 1024}:
        return f"{value}go"
    return f"{value}g"


def title_tokens(value):
    return [token for token in normalize_title(value).split() if len(token) > 1 and token not in STOPWORDS]


def title_fingerprint(value, stop_tokens=frozenset()):
    tokens = sorted({token for token in title_tokens(value) if token not in stop_tokens})
    return " ".join(tokens) if len(tokens) >= 3 else ""
