"""Streaming shop file discovery and row iteration (memory-safe for 100+ MB files)."""

from pathlib import Path

import ijson


def discover_shops(input_root):
    """Return {shop_name: products_detailed.json path}, sorted by shop name."""
    root = Path(input_root)
    return {
        path.parent.name: path for path in sorted(root.glob("*/products_detailed.json")) if path.is_file()
    }


def stream_shop_rows(path):
    """Yield product row dicts from a shop JSON file without loading it fully.

    Handles both top-level arrays and {"products"/"items"/"data"/"results": [...]} wrappers.
    """
    path = Path(path)
    with path.open("rb") as handle:
        first_token = _first_nonspace_byte(handle)
        handle.seek(0)
        if first_token == b"[":
            yield from ijson.items(handle, "item", use_float=True)
            return
        # Object wrapper: probe known list keys one at a time.
        for key in ("products", "items", "data", "results"):
            handle.seek(0)
            found_any = False
            try:
                for row in ijson.items(handle, f"{key}.item", use_float=True):
                    found_any = True
                    yield row
            except ijson.JSONError:
                continue
            if found_any:
                return


def _first_nonspace_byte(handle):
    while True:
        byte = handle.read(1)
        if not byte or not byte.isspace():
            return byte


def flatten(obj, max_list_items=4):
    """Flatten nested dict/list into [(dotted.path, str_value)] pairs."""
    values = []
    stack = [("", obj)]
    while stack:
        path, value = stack.pop()
        if isinstance(value, dict):
            for key, child in value.items():
                stack.append((f"{path}.{key}" if path else str(key), child))
        elif isinstance(value, list):
            for child in value[:max_list_items]:
                stack.append((f"{path}[]", child))
        elif value is not None and str(value).strip():
            values.append((path, str(value).strip()))
    return values
