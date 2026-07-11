import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


def make_product(
    pid="shop_a:u:1",
    shop="shop_a",
    title="PC Portable HP Victus 15 i5-12450H 16Go 512Go RTX 3050",
    brand="hp",
    sku="ABC123",
    price=2500.0,
    barcodes=None,
    sku_trust="trusted",
    **attr_overrides,
):
    from matcher.normalize.attributes import extract_attributes
    from matcher.normalize.text import normalize_title, title_fingerprint, title_tokens

    attrs = extract_attributes(title)
    attrs.update(attr_overrides)
    return {
        "id": pid,
        "shop": shop,
        "url": f"https://{shop}.tn/p/{pid.split(':')[-1]}",
        "title": title,
        "normalized_title": normalize_title(title),
        "title_tokens": sorted(set(title_tokens(title))),
        "title_fp": title_fingerprint(title),
        "brand": brand,
        "normalized_brand": brand,
        "sku": sku,
        "normalized_sku": sku or "",
        "barcodes": barcodes or [],
        "identifiers": [],
        "price": price,
        "stock_status": "in_stock",
        "category": "informatique",
        "overview": "",
        "specifications": {},
        "attrs": attrs,
        "sku_trust": sku_trust,
        "content_hash": f"hash-{pid}",
    }


@pytest.fixture
def product_factory():
    return make_product
