"""AI judgement schema, validation, and robust JSON extraction."""

import json
import re

PROMPT_VERSION = "v3-pair-batch-1"

RELATIONSHIPS = {
    "exact_match",
    "same_family",
    "related",
    "reject",
    "needs_human",
}

RECOMMENDED_ACTIONS = {"accept", "family", "related", "reject", "review"}


def validate_judgement(value):
    """Validate one pair judgement dict. Returns (ok, normalized_or_errors)."""
    if not isinstance(value, dict):
        return False, ["judgement must be an object"]
    errors = []

    relationship = value.get("relationship")
    if relationship not in RELATIONSHIPS:
        errors.append(f"invalid relationship: {relationship!r}")

    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        errors.append("confidence must be a number in [0,1]")

    reason = value.get("reason")
    if not isinstance(reason, str):
        errors.append("reason must be a string")

    conflicts = value.get("conflicts", [])
    if not isinstance(conflicts, list) or not all(isinstance(c, str) for c in conflicts):
        errors.append("conflicts must be a list of strings")

    if errors:
        return False, errors

    assert isinstance(confidence, (int, float)) and isinstance(reason, str)
    return True, {
        "relationship": relationship,
        "confidence": float(confidence),
        "reason": reason.strip()[:600],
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

    expected = set(expected_pair_ids)
    judgements = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        pid = item.get("pair_id")
        if pid not in expected:
            continue
        ok, normalized = validate_judgement(item)
        if ok:
            judgements[pid] = normalized
    return judgements
