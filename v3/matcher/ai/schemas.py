"""AI judgement schema, validation, and robust JSON extraction."""

import json
import re

PROMPT_VERSION = "v3-pair-batch-2-terse"

RELATIONSHIPS = {
    "exact_match",
    "same_family",
    "related",
    "reject",
    "needs_human",
}

RECOMMENDED_ACTIONS = {"accept", "family", "related", "reject", "review"}


def _coerce_confidence(raw):
    """Return a confidence in [0,1], or None if it cannot be read as one.

    A model that answers 95 rather than 0.95 means the same thing, and rejecting it
    would re-send the whole batch at full price. Percent-style values are the one
    ambiguity worth absorbing; anything else is a genuine format error.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if 0.0 <= value <= 1.0:
        return value
    if 1.0 < value <= 100.0:
        return value / 100.0
    return None


def validate_judgement(value):
    """Validate one pair judgement dict. Returns (ok, normalized_or_errors).

    Only relationship and confidence are required: those are the two fields the
    pipeline routes on. reason and conflicts are accepted when present (older cached
    verdicts carry them) but are no longer requested, because nothing reads them.
    """
    if not isinstance(value, dict):
        return False, ["judgement must be an object"]
    errors = []

    relationship = value.get("rel", value.get("relationship"))
    if relationship not in RELATIONSHIPS:
        errors.append(f"invalid relationship: {relationship!r}")

    confidence = _coerce_confidence(value.get("conf", value.get("confidence")))
    if confidence is None:
        errors.append("confidence must be a number in [0,1]")

    if errors:
        return False, errors

    reason = value.get("reason")
    reason = reason.strip()[:600] if isinstance(reason, str) else ""
    conflicts = value.get("conflicts")
    if not isinstance(conflicts, list) or not all(isinstance(c, str) for c in conflicts):
        conflicts = []

    assert confidence is not None
    return True, {
        "relationship": relationship,
        "confidence": float(confidence),
        "reason": reason,
        "conflicts": sorted(set(conflicts)),
    }


def extract_json(text):
    """Pull the first JSON object/array from a model response (handles markdown fences and chatter)."""
    if not text:
        return None
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Balanced-brace scan for first object.
    for open_char, close_char in (("{", "}"), ("[", "]")):
        start = text.find(open_char)
        if start == -1:
            continue
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == open_char:
                depth += 1
            elif char == close_char:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : index + 1])
                    except json.JSONDecodeError:
                        break
    return None


def parse_batch_response(text, expected_pair_ids):
    """Parse a batch judgement response. Returns {pair_id: judgement} for valid entries only."""
    payload = extract_json(text)
    if payload is None:
        return {}
    if isinstance(payload, dict):
        items = payload.get("items") or payload.get("judgements") or payload.get("results")
        if items is None and "pair_id" in payload:
            items = [payload]
        if items is None:
            return {}
    elif isinstance(payload, list):
        items = payload
    else:
        return {}

    ordered = list(expected_pair_ids)
    expected = set(ordered)
    judgements = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        pid = _resolve_pair_id(item, ordered, expected)
        if pid is None:
            continue
        ok, normalized = validate_judgement(item)
        if ok:
            judgements[pid] = normalized
    return judgements


def _resolve_pair_id(item, ordered, expected):
    """Map one verdict back to its pair_id.

    The prompt addresses pairs by 1-based position, so an integer index is the normal
    case; a full pair_id is still honoured so a verdict cached under the previous
    prompt version still parses. An index outside the batch is dropped rather than
    clamped -- guessing which pair the model meant would mislabel a product.
    """
    raw = item.get("id", item.get("pair_id"))
    if isinstance(raw, str):
        if raw in expected:
            return raw
        raw = raw.strip()
    try:
        index = int(raw)
    except (TypeError, ValueError):
        return None
    if 1 <= index <= len(ordered):
        return ordered[index - 1]
    return None
