"""Rule scoring: fast paths, conflicts, routing thresholds."""

from conftest import make_product

from matcher.score.rules import score_pair


def test_same_barcode_is_match():
    left = make_product(pid="a:1", shop="shop_a", barcodes=["1234567890123"])
    right = make_product(pid="b:1", shop="shop_b", barcodes=["1234567890123"], sku="OTHER")
    result = score_pair(left, right)
    assert result["decision"] == "match"
    assert result["method"] == "barcode"


def test_trusted_sku_fast_path():
    left = make_product(pid="a:1", shop="shop_a", sku="ABC123")
    right = make_product(pid="b:1", shop="shop_b", sku="ABC123")
    result = score_pair(left, right)
    assert result["decision"] == "match"
    assert result["method"] == "sku"


def test_untrusted_sku_not_fast_path():
    left = make_product(pid="a:1", shop="shop_a", sku="ABC123", sku_trust="unsafe")
    right = make_product(pid="b:1", shop="shop_b", sku="ABC123")
    result = score_pair(left, right)
    assert result["method"] != "sku" or result["decision"] != "match"


def test_brand_conflict_rejects():
    left = make_product(pid="a:1", shop="shop_a", brand="hp", sku="")
    right = make_product(pid="b:1", shop="shop_b", brand="lenovo", sku="")
    result = score_pair(left, right)
    assert result["decision"] == "reject"
    assert "brand_conflict" in result["conflicts"]


def test_gpu_conflict_rejects():
    left = make_product(
        pid="a:1",
        shop="shop_a",
        sku="",
        title="PC HP Victus 15 i5-12450H 16Go 512Go RTX 3050",
    )
    right = make_product(
        pid="b:1",
        shop="shop_b",
        sku="",
        title="PC HP Victus 15 i5-12450H 16Go 512Go RTX 4060",
    )
    result = score_pair(left, right)
    assert result["decision"] == "reject"
    assert "gpu_conflict" in result["conflicts"]


def test_ram_difference_is_soft_conflict():
    left = make_product(pid="a:1", shop="shop_a", sku="", title="PC HP Victus 15 8Go 512Go")
    right = make_product(pid="b:1", shop="shop_b", sku="", title="PC HP Victus 15 16Go 512Go")
    result = score_pair(left, right)
    assert result["decision"] != "match"
    assert "ram_conflict" in result["conflicts"]


def test_identical_titles_same_brand_match():
    title = "Souris Logitech M185 Sans Fil Grise"
    left = make_product(pid="a:1", shop="shop_a", sku="", brand="logitech", title=title)
    right = make_product(pid="b:1", shop="shop_b", sku="", brand="logitech", title=title)
    result = score_pair(left, right, emb_sim=0.97)
    assert result["decision"] == "match"


def test_unrelated_products_low_confidence():
    left = make_product(pid="a:1", shop="shop_a", sku="", brand="", title="Cable HDMI 2m")
    right = make_product(
        pid="b:1", shop="shop_b", sku="", brand="", title="Refrigerateur Samsung 500L NoFrost"
    )
    result = score_pair(left, right, emb_sim=0.1, bm25=0.0)
    assert result["decision"] != "match"
    assert result["confidence"] < 0.45  # router auto-rejects below this threshold
