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


def test_aftermarket_vs_original_rejects():
    """An 'adaptable' charger is a different product from the original at 3.6x the price.

    Titles differ by one word, so similarity scoring merged 584 such pairs before this
    became a hard conflict.
    """
    left = make_product(
        pid="a:1",
        shop="shop_a",
        sku="",
        brand="lenovo",
        price=179.0,
        title="Chargeur Original LENOVO Pour PC Portable 65W Type-C 20V 3.25A",
    )
    right = make_product(
        pid="b:1",
        shop="shop_b",
        sku="",
        brand="lenovo",
        price=49.0,
        title="Chargeur Lenovo Adaptable 65W 20V 3.25A",
    )
    result = score_pair(left, right, emb_sim=0.96)
    assert result["decision"] == "reject"
    assert "sourcing_conflict" in result["conflicts"]


def test_same_sourcing_does_not_conflict():
    left = make_product(
        pid="a:1", shop="shop_a", sku="", brand="lenovo", title="Chargeur Lenovo Adaptable 65W"
    )
    right = make_product(
        pid="b:1", shop="shop_b", sku="", brand="lenovo", title="Chargeur Lenovo Adaptable 65W 20V"
    )
    assert "sourcing_conflict" not in score_pair(left, right, emb_sim=0.96)["conflicts"]


def test_unmarked_title_is_not_assumed_original():
    """Absence of a marker means unknown; only an explicit disagreement may reject."""
    left = make_product(
        pid="a:1", shop="shop_a", sku="", brand="lenovo", title="Chargeur Lenovo 65W 20V 3.25A"
    )
    right = make_product(
        pid="b:1", shop="shop_b", sku="", brand="lenovo", title="Chargeur Lenovo Adaptable 65W"
    )
    assert "sourcing_conflict" not in score_pair(left, right, emb_sim=0.96)["conflicts"]


def test_sourcing_falls_back_to_title_for_cached_catalogs():
    """Catalogs cached before `sourcing` existed have no such attr; the title still has it.

    The catalog fingerprint keys on input file mtimes, not extractor code, so without this
    fallback the rule would silently do nothing on every resumed run.
    """
    from matcher.score.rules import _compatibility

    left = make_product(
        pid="a:1", shop="shop_a", brand="lenovo", title="Chargeur Original LENOVO 65W Type-C"
    )
    right = make_product(
        pid="b:1", shop="shop_b", brand="lenovo", title="Chargeur Lenovo Adaptable 65W"
    )
    conflicts, _ = _compatibility(left, right, {}, {})  # {} == pre-existing cached catalog
    assert "sourcing_conflict" in conflicts


def test_one_sided_tier_marker_is_not_a_hard_conflict():
    """`tiers` is mined from spec prose using ordinary words (air, max, pro, ultra...).

    One shop writing "Ultra HD" in its specifications must not hard-reject a byte-identical
    title at another shop that stayed silent -- that fired before the reranker or Opus saw
    the pair, and hard rejects are now clustering constraints too.
    """
    # `tiers` is an extracted attribute, so the asymmetry is set directly: only the shop
    # whose spec sheet said "Ultra HD" carries a marker.
    left = make_product(
        pid="a:1", shop="shop_a", sku="", brand="hisense",
        title='TV Hisense 43A4200G 43" UHD Android Smart Tv Noir',
        tiers=["ultra"],
    )
    right = make_product(
        pid="b:1", shop="shop_b", sku="", brand="hisense",
        title='TV Hisense 43A4200G 43" UHD Android Smart Tv Noir',
        tiers=[],
    )
    assert left["attrs"]["tiers"] and not right["attrs"]["tiers"], "the asymmetry must be real"
    result = score_pair(left, right, emb_sim=0.99)
    assert "tier_conflict" not in result["conflicts"]
    assert result["decision"] != "reject"


def test_two_different_declared_tiers_still_conflict():
    """The rule must keep working when both sides actually state a tier."""
    left = make_product(
        pid="a:1", shop="shop_a", sku="", brand="apple",
        title="Apple iPhone 16 Pro 256Go", tiers=["pro"],
    )
    right = make_product(
        pid="b:1", shop="shop_b", sku="", brand="apple",
        title="Apple iPhone 16 Max 256Go", tiers=["max"],
    )
    assert "tier_conflict" in score_pair(left, right, emb_sim=0.97)["conflicts"]


def test_the_word_core_does_not_change_the_cpu_identity():
    """`(core)?` was a capture group, so writing "Core i5" vs "i5" produced two CPUs.

    cpu_conflict is a HARD conflict, so the same chip written two ways rejected itself.
    """
    left = make_product(
        pid="a:1", shop="shop_a", sku="", brand="hp",
        title="Pc Portable HP ProBook 460 G11 Core Ultra 5 125U 8Go 512Go SSD",
    )
    right = make_product(
        pid="b:1", shop="shop_b", sku="", brand="hp",
        title="Pc Portable HP ProBook 460 G11 Ultra 5 125U 8 Go DDR5 512 Go SSD",
    )
    assert left["attrs"]["cpu"] == right["attrs"]["cpu"] == "ultra5125u"
    assert "cpu_conflict" not in score_pair(left, right, emb_sim=0.956)["conflicts"]


def test_genuinely_different_cpus_still_conflict():
    left = make_product(pid="a:1", shop="shop_a", sku="", brand="hp", title="HP ProBook Core i5-1235U")
    right = make_product(pid="b:1", shop="shop_b", sku="", brand="hp", title="HP ProBook Core i7-1355U")
    assert "cpu_conflict" in score_pair(left, right, emb_sim=0.95)["conflicts"]
