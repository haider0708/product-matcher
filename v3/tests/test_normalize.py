"""Golden tests for text normalization, attributes, brands, identifiers."""

from matcher.normalize.attributes import extract_attributes
from matcher.normalize.brands import extract_brand, normalize_brand, reconcile_brand
from matcher.normalize.identifiers import identifier_strength
from matcher.normalize.text import (
    clean_display,
    fix_mojibake,
    normalize_sku,
    normalize_title,
    title_tokens,
)


def test_mojibake_repair():
    assert fix_mojibake("RÃ©fÃ©rence") == "Référence"
    assert fix_mojibake("normal text") == "normal text"


def test_clean_display_strips_html():
    assert clean_display("<b>PC&nbsp;Portable</b>  HP") == "PC Portable HP"


def test_normalize_title_units():
    result = normalize_title('PC HP 16 Go RAM 512Go SSD 1 To 144 Hz 15.6"')
    assert "16go" in result
    assert "512go" in result
    assert "1to" in result
    assert "144hz" in result
    assert "15.6in" in result


def test_title_tokens_drop_stopwords():
    tokens = title_tokens("PC Portable HP avec souris pour le bureau")
    assert "avec" not in tokens
    assert "pour" not in tokens
    assert "portable" in tokens


def test_normalize_sku():
    assert normalize_sku("ab-12.cd/3") == "AB12CD3"


def test_attribute_extraction_laptop():
    attrs = extract_attributes(
        'PC Portable HP Victus 15-fa0023nk i5-12450H 16 Go 512 Go SSD RTX 3050 15.6" 144Hz Noir'
    )
    assert attrs["ram_gb"] == 16
    assert attrs["storage_gb"] == 512
    assert attrs["gpu"] == "rtx3050"
    assert attrs["cpu"] and "12450" in attrs["cpu"]
    assert attrs["screen_in"] == 15.6
    assert attrs["refresh_rate_hz"] == 144
    assert attrs["color"] == "noir"
    assert any("fa0023" in token for token in attrs["model_tokens"])


def test_attribute_extraction_phone_storage_to():
    attrs = extract_attributes("Samsung Galaxy S24 Ultra 12Go 1To 5G Titanium")
    assert attrs["ram_gb"] == 12
    assert attrs["storage_gb"] == 1024
    assert attrs["network"] == "5g"


def test_bundle_and_pack():
    attrs = extract_attributes("Pack de 3 Cafetiere Moulinex avec dosettes offertes")
    assert attrs["bundle"] is True
    assert attrs["pack_size"] == 3


def test_brand_alias_and_extract():
    assert normalize_brand("Hewlett Packard") == "hp"
    brand, source = extract_brand("", "pc portable lenovo ideapad 3", [])
    assert brand == "lenovo"
    assert source == "title"


def test_brand_fuzzy_reconcile():
    assert reconcile_brand("samsungg", {"samsung", "sony"}) == "samsung"
    assert reconcile_brand("zzzz", {"samsung", "sony"}) == "zzzz"


def test_identifier_strength():
    assert identifier_strength("1234567890123", "barcode") == "strong_barcode"
    assert identifier_strength("AB12CD34", "sku") == "strong_model_like"
    assert identifier_strength("123", "sku") == "bad"
    assert identifier_strength("12345", "sku") == "collision_prone_numeric"
